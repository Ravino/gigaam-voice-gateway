#!/usr/bin/env python3
"""OpenVINO session wrappers with an onnxruntime-compatible surface.

GigaAM's ONNX streaming code only needs get_inputs(), get_outputs() and
run(None, feeds). These wrappers let the stock OnnxGigaAMStreaming class run
the frontend and encoder on Intel GPU or NPU while the tiny RNNT heads stay
on onnxruntime CPU.
"""
import threading
import time

import numpy as np
import openvino as ov

_CORE = None
_CORE_LOCK = threading.Lock()


def get_core():
    global _CORE
    with _CORE_LOCK:
        if _CORE is None:
            _CORE = ov.Core()
        return _CORE


def _type_name(element_type):
    if element_type in (ov.Type.f32, ov.Type.f16, ov.Type.bf16, ov.Type.f64):
        return "tensor(float)"
    if element_type in (ov.Type.i64, ov.Type.i32, ov.Type.i16, ov.Type.i8):
        return "tensor(int64)"
    return str(element_type)


class _Port:
    __slots__ = ("name", "shape", "type")

    def __init__(self, output, name=None):
        self.name = name or output.get_any_name()
        shape = output.get_partial_shape()
        self.shape = [
            dim.get_length() if dim.is_static else None for dim in shape
        ]
        self.type = _type_name(output.get_element_type())


class OVSession:
    """Compiled OpenVINO model that mimics an onnxruntime InferenceSession."""

    def __init__(self, path, device="NPU", shapes=None, cache_dir=None,
                 num_threads=None, fix_cache_valid=False):
        core = get_core()
        if cache_dir:
            try:
                core.set_property(device, {"CACHE_DIR": str(cache_dir)})
            except Exception:
                pass
        model = core.read_model(str(path))
        # Capture canonical ONNX names before reshape; reshape adds internal aliases.
        input_names = [output.get_any_name() for output in model.inputs]
        output_names = [output.get_any_name() for output in model.outputs]
        if shapes:
            model.reshape(shapes)
        config = {}
        if device.upper() == "CPU" and num_threads:
            config["INFERENCE_NUM_THREADS"] = num_threads
        self.compiled = core.compile_model(model, device, config)
        self._inputs = [
            _Port(output, name)
            for output, name in zip(self.compiled.inputs, input_names, strict=True)
        ]
        self._output_ports = list(self.compiled.outputs)
        self._outputs = [
            _Port(output, name)
            for output, name in zip(self._output_ports, output_names, strict=True)
        ]
        self._fix_cache_valid = fix_cache_valid
        self._cache_valid_index = next(
            (i for i, port in enumerate(self._outputs) if port.name == "next_cache_valid"),
            None,
        )
        self._lengths_index = next(
            (i for i, port in enumerate(self._outputs) if port.name == "encoded_lengths"),
            None,
        )
        self._cache_valid_cap = 32
        for port in self._inputs:
            if port.name == "cache_0" and port.shape and len(port.shape) > 1:
                self._cache_valid_cap = int(port.shape[1])
        self.total_run_s = 0.0
        self.total_calls = 0
        self._lock = threading.Lock()
        self._request_obj = None
        self._input_names = [port.name for port in self._inputs]
        self._device = device

    def get_inputs(self):
        return self._inputs

    def get_outputs(self):
        return self._outputs

    def get_providers(self):
        return [self._device]

    def _request(self):
        if self._request_obj is None:
            self._request_obj = self.compiled.create_infer_request()
        return self._request_obj

    def run(self, output_names, feeds):
        started = time.perf_counter()
        values = [np.ascontiguousarray(feeds[name]) for name in self._input_names]
        with self._lock:
            result = self._request().infer(
                dict(zip(self._input_names, values, strict=True))
            )
            outputs = [np.array(result[port], copy=True) for port in self._output_ports]
        if (
            self._fix_cache_valid
            and self._cache_valid_index is not None
            and self._lengths_index is not None
        ):
            previous = int(np.asarray(feeds["cache_valid"]).reshape(-1)[0])
            frames = int(np.asarray(outputs[self._lengths_index]).reshape(-1)[0])
            dtype = outputs[self._cache_valid_index].dtype
            outputs[self._cache_valid_index] = np.array(
                [min(previous + frames, self._cache_valid_cap)], dtype=dtype
            )
        self.total_run_s += time.perf_counter() - started
        self.total_calls += 1
        return outputs
