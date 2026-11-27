"""Bind an Intent artifact once; construct Python integration only on explicit use."""
from ..model import PreparedCall


def checked_call(call, tolerance=None, *, cuda_graph=False, device_type='cuda', note='', status='pass', owners=None):
    """Attach a workload's numerical contract to its one prepared invocation."""
    if call is None:
        from ..model import ExpressionGap
        raise ExpressionGap(note or status)
    if not isinstance(call, PreparedCall):
        raise TypeError("implementation preparation must return PreparedCall")
    call.tolerance = tolerance
    call.owners = owners
    if call.device == 'cpu' and device_type == 'cuda':
        call.device = 'cuda'
    call.metadata['note'] = note
    return call


def native_samples(measure):
    def sample(settings):
        for _ in range(settings.warmup):
            measure()
        return [measure() for _ in range(settings.samples)]
    return sample


def native_selection(call, kernel):
    """Expose V1 public observations, retaining missing provider timings as null."""
    from intent import PreparedSequence
    if isinstance(call, PreparedSequence):
        return {"members": [_selection(observed) for observed in call.observations]}
    observed = getattr(call, "observation", None)
    return _selection(observed)


def _selection(observed):
    return dict(
        winner_configuration=dict(observed.configuration) if observed and observed.configuration else None,
        artifact_format="emitted-source",
        trials_us=[dict(configuration=dict(c.configuration or ()), status=c.status,
                        us=None if c.elapsed_ms is None else 1000*c.elapsed_ms)
                   for c in observed.candidates] if observed else [],
    )


def intent_call(artifact, arguments, *, device='cpu', reset=None, observe=None,
                host_factory=None, bindings=None):
    bindings = {} if bindings is None else bindings
    call = artifact.prepare(*arguments, **bindings)
    observe = observe or (lambda result: result)
    host = {}

    def host_run():
        if 'invoke' not in host:
            host['invoke'] = host_factory() if host_factory else lambda: artifact.run(*arguments, **bindings)
        host['output'] = host['invoke']()

    metadata = {'artifacts': [str(a.cache_directory) for a in getattr(artifact, 'artifacts', ())],
                'operator_entry': 'prepared_launch',
                'host_entry': 'torch_compile_custom_op' if host_factory else 'artifact.run'}
    if device == 'cpu':
        prepared = intent_sequence(call, lambda: observe(call.result()), reset=reset,
                               host_run=host_run, host_result=lambda: observe(host['output']),
                               metadata=metadata)
        prepared.tuning_report=lambda: native_selection(call, artifact)
        return prepared
    def compile_native():
        call.compile()
        snap = getattr(call, "observation", None)
        if snap is not None and snap.provider == "cutile":
            from dataclasses import asdict
            rows = [asdict(c) for c in snap.candidates]
            metadata["cold_compile"] = {"candidate_count": len(rows), "rows": rows,
                "instrumentation": "cuTile bound native compilation observations"}
    return PreparedCall(
        launch=call.launch, result=lambda: observe(call.result()), compile=compile_native,
        reset=reset, device=device,
        metadata=metadata,
        host_run=host_run, host_result=lambda: observe(host['output']),
        tuning_report=lambda: native_selection(call,artifact),
    )


class IntentSequence:
    """Bind outputs and workspace once for a complete multi-kernel CPU operator."""
    def __init__(self):
        self.calls = []
        self.artifacts = []

    def add(self, artifact, *arguments, **bindings):
        call = artifact.prepare(*arguments, **bindings)
        self.calls.append(call)
        self.artifacts.append(artifact)
        return call.result()

    def prepared(self, result, *, reset=None, host_run=None, host_result=None, initializations=()):
        from intent import PreparedSequence
        fills = tuple(self.artifacts[0].prepare_fill(buffer, value) for buffer, value in initializations)
        sequence = PreparedSequence((*fills, *self.calls), outputs=None, owners=self.artifacts)
        return intent_sequence(sequence, result, reset=reset, host_run=host_run, host_result=host_result,
                               metadata={'artifacts': [str(a.cache_directory) for kernel in self.artifacts for a in kernel.artifacts]})


def intent_sequence(call, result, *, reset=None, host_run=None, host_result=None, metadata=None, release=None):
    from intent import PreparedSequence
    if isinstance(call, (tuple, list)):
        call = PreparedSequence(call, outputs=None)
    native = {}
    restore = reset or (lambda: None)
    call_metadata = {**(metadata or {}), 'operator_entry': 'prepared_native_sequence',
                     'kernel_count': call.kernel_count if isinstance(call, PreparedSequence) else 1,
                     'initialization_count': call.initialization_count if isinstance(call, PreparedSequence) else 0}

    def measure(settings):
        from compilerinfra_bench import NativeSequence, sample_timer
        if not native:
            native['timer'] = NativeSequence((call,))
        return sample_timer(native['timer'], settings, restore, metadata=call_metadata)

    def close():
        if native:
            native['timer'].close()
        if release is not None:
            release()

    def observations():
        if isinstance(call, PreparedSequence):
            return call.observations
        current = call.observation
        return () if current is None else (current,)

    return PreparedCall(call.launch, result, compile=call.compile, reset=reset,
                        native_measure=measure, timing='cpu_native_monotonic', close=close,
                        host_run=host_run or call.launch, host_result=host_result or result,
                        metadata=call_metadata, owners=call, compiler_observations=observations)
