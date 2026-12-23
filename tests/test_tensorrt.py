import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from inference.base_detector import Detector
from inference.tensorrt_detector import (
    TensorRTDetector,
    load_class_names,
    numpy_dtype,
)


class TensorRTDetectorTest(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.engine = self.root / "model.engine"
        self.engine.write_bytes(b"engine")
        self.classes = self.root / "classes.yaml"
        self.classes.write_text("names:\n  0: person\n", encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def make_backend(self, input_dtype="FLOAT", output_dtype="FLOAT"):
        context = SimpleNamespace(
            addresses={}, execute_count=0, destroyed=False
        )

        def set_tensor_address(name, pointer):
            context.addresses[name] = pointer
            return True

        def execute_async_v3(stream):
            context.execute_count += 1
            return True

        context.set_tensor_address = set_tensor_address
        context.execute_async_v3 = execute_async_v3
        engine = SimpleNamespace(
            num_io_tensors=2,
            get_tensor_name=lambda index: "images" if index == 0 else "output0",
            get_tensor_mode=lambda name: (
                "INPUT" if name == "images" else "OUTPUT"
            ),
            get_tensor_shape=lambda name: (
                (1, 3, 4, 4) if name == "images" else (1, 2, 6)
            ),
            get_tensor_dtype=lambda name: (
                input_dtype if name == "images" else output_dtype
            ),
            create_execution_context=lambda: context,
        )
        runtime = SimpleNamespace(
            deserialize_cuda_engine=lambda data: engine
        )
        data_type = SimpleNamespace(FLOAT="FLOAT", HALF="HALF")
        class Logger:
            ERROR = 0

            def __init__(self, severity):
                self.severity = severity

        trt = SimpleNamespace(
            Logger=Logger,
            Runtime=lambda logger: runtime,
            TensorIOMode=SimpleNamespace(INPUT="INPUT"),
            DataType=data_type,
        )
        calls = {"memcpy": [], "free": [], "destroy": []}
        cudart = SimpleNamespace(
            cudaError_t=SimpleNamespace(cudaSuccess=0),
            cudaMemcpyKind=SimpleNamespace(
                cudaMemcpyHostToDevice=1,
                cudaMemcpyDeviceToHost=2,
            ),
            cudaMalloc=lambda size: (0, 1000 + size),
            cudaStreamCreate=lambda: (0, 55),
            cudaMemcpyAsync=lambda *args: (
                calls["memcpy"].append(args) or (0,)
            ),
            cudaStreamSynchronize=lambda stream: (0,),
            cudaFree=lambda pointer: calls["free"].append(pointer) or (0,),
            cudaStreamDestroy=lambda stream: (
                calls["destroy"].append(stream) or (0,)
            ),
        )
        return trt, cudart, context, calls

    def test_load_class_names(self):
        self.assertEqual(load_class_names(self.classes), {0: "person"})

    def test_numpy_dtype_supports_fp32_and_fp16(self):
        trt = SimpleNamespace(DataType=SimpleNamespace(FLOAT="F", HALF="H"))
        self.assertEqual(numpy_dtype("F", trt), np.float32)
        self.assertEqual(numpy_dtype("H", trt), np.float16)
        with self.assertRaises(TypeError):
            numpy_dtype("INT8", trt)

    def test_fp32_infer_and_close_use_cuda_contract(self):
        trt, cudart, context, calls = self.make_backend()
        detector = TensorRTDetector(
            self.engine, self.classes,
            trt_module=trt, cudart=cudart,
        )
        self.assertIsInstance(detector, Detector)
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        detections, timing = detector.infer(image)

        self.assertEqual(detections, [])
        self.assertEqual(context.execute_count, 1)
        self.assertEqual(len(calls["memcpy"]), 2)
        self.assertEqual(detector.input_dtype, np.float32)
        self.assertIn("inference_ms", timing)
        detector.close()
        detector.close()
        self.assertEqual(len(calls["free"]), 2)
        self.assertEqual(calls["destroy"], [55])
        with self.assertRaises(RuntimeError):
            detector.infer(image)

    def test_fp16_io_is_supported(self):
        trt, cudart, context, calls = self.make_backend("HALF", "HALF")
        detector = TensorRTDetector(
            self.engine, self.classes,
            trt_module=trt, cudart=cudart,
        )
        self.assertEqual(detector.input_dtype, np.float16)
        self.assertEqual(detector.output_dtype, np.float16)
        detector.infer(np.zeros((8, 8, 3), dtype=np.uint8))
        detector.close()


if __name__ == "__main__":
    unittest.main()
