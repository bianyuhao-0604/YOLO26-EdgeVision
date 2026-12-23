import time
from pathlib import Path

import numpy as np
import yaml

from inference.postprocess import postprocess_predictions
from inference.preprocess import preprocess_image


def load_class_names(path):
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    names = data["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    return {int(key): str(value) for key, value in names.items()}


def numpy_dtype(trt_dtype, trt_module):
    if trt_dtype == trt_module.DataType.FLOAT:
        return np.float32
    if trt_dtype == trt_module.DataType.HALF:
        return np.float16
    raise TypeError(f"Unsupported TensorRT dtype: {trt_dtype}")


class TensorRTDetector:

    def __init__(
        self,
        engine_path,
        classes_path,
        conf_threshold=0.25,
        trt_module=None,
        cudart=None,
    ):
        engine_path = Path(engine_path)
        if not engine_path.is_file():
            raise FileNotFoundError(engine_path)
        self.conf_threshold = conf_threshold
        self.names = load_class_names(classes_path)
        self._closed = False

        if trt_module is None:
            try:
                import tensorrt as trt_module
            except ImportError as error:
                raise RuntimeError(
                    "TensorRT Python bindings are required on the Jetson"
                ) from error
        if cudart is None:
            try:
                from cuda.bindings import runtime as cudart
            except ImportError:
                try:
                    from cuda import cudart
                except ImportError as error:
                    raise RuntimeError(
                        "CUDA Python runtime bindings are required"
                    ) from error

        self._cudart = cudart
        self._engine_bytes = engine_path.read_bytes()
        logger = trt_module.Logger(trt_module.Logger.ERROR)
        runtime = trt_module.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(self._engine_bytes)
        if engine is None:
            raise RuntimeError("Failed to deserialize TensorRT engine")
        self._context = engine.create_execution_context()
        if self._context is None:
            raise RuntimeError("Failed to create TensorRT execution context")

        input_names = []
        output_names = []
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            if engine.get_tensor_mode(name) == trt_module.TensorIOMode.INPUT:
                input_names.append(name)
            else:
                output_names.append(name)
        if len(input_names) != 1 or len(output_names) != 1:
            raise ValueError("Expected one input and one output tensor")

        self.input_name = input_names[0]
        self.output_name = output_names[0]
        self.input_shape = tuple(engine.get_tensor_shape(self.input_name))
        self.output_shape = tuple(engine.get_tensor_shape(self.output_name))
        if (
            len(self.input_shape) != 4
            or self.input_shape[0] != 1
            or any(size <= 0 for size in self.input_shape)
        ):
            raise ValueError(f"Unsupported input shape: {self.input_shape}")
        if (
            len(self.output_shape) != 3
            or self.output_shape[-1] != 6
            or any(size <= 0 for size in self.output_shape)
        ):
            raise ValueError(f"Unsupported output shape: {self.output_shape}")

        self.input_h = int(self.input_shape[2])
        self.input_w = int(self.input_shape[3])
        self.input_dtype = numpy_dtype(
            engine.get_tensor_dtype(self.input_name), trt_module
        )
        self.output_dtype = numpy_dtype(
            engine.get_tensor_dtype(self.output_name), trt_module
        )
        self._buffers = {}
        for name, shape, dtype in [
            (self.input_name, self.input_shape, self.input_dtype),
            (self.output_name, self.output_shape, self.output_dtype),
        ]:
            host = np.zeros(shape, dtype=dtype)
            device = self._cuda_value(cudart.cudaMalloc(host.nbytes))
            self._buffers[name] = (host, device)
            if not self._context.set_tensor_address(name, device):
                raise RuntimeError(f"Failed to set tensor address: {name}")
        self._stream = self._cuda_value(cudart.cudaStreamCreate())

    def _cuda_value(self, result):
        if result[0] != self._cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"CUDA call failed: {result[0]}")
        return result[1] if len(result) > 1 else None

    def infer(self, image):
        if self._closed:
            raise RuntimeError("Detector is closed")
        start = time.perf_counter()
        tensor, ratio, left, top = preprocess_image(
            image, self.input_h, self.input_w
        )
        input_array = np.ascontiguousarray(tensor, dtype=self.input_dtype)
        input_host, input_device = self._buffers[self.input_name]
        np.copyto(input_host, input_array)
        preprocess_end = time.perf_counter()

        self._cuda_value(self._cudart.cudaMemcpyAsync(
            input_device,
            input_host.ctypes.data,
            input_host.nbytes,
            self._cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
            self._stream,
        ))
        if not self._context.execute_async_v3(self._stream):
            raise RuntimeError("TensorRT execution failed")
        output_host, output_device = self._buffers[self.output_name]
        self._cuda_value(self._cudart.cudaMemcpyAsync(
            output_host.ctypes.data,
            output_device,
            output_host.nbytes,
            self._cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
            self._stream,
        ))
        self._cuda_value(self._cudart.cudaStreamSynchronize(self._stream))
        inference_end = time.perf_counter()

        detections = postprocess_predictions(
            output_host.astype(np.float32),
            ratio,
            left,
            top,
            image.shape,
            self.conf_threshold,
            self.names,
        )
        end = time.perf_counter()
        timing = {
            "preprocess_ms": (preprocess_end - start) * 1000,
            "inference_ms": (inference_end - preprocess_end) * 1000,
            "postprocess_ms": (end - inference_end) * 1000,
            "total_ms": (end - start) * 1000,
        }
        return detections, timing

    def close(self):
        if self._closed:
            return
        self._closed = True
        for host, device in self._buffers.values():
            self._cuda_value(self._cudart.cudaFree(device))
        self._cuda_value(self._cudart.cudaStreamDestroy(self._stream))
