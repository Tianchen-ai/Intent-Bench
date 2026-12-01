"""The discovery surface shared by the terminal and Agent tools."""


def list_workloads():
    from .registry import workloads
    return [dict(item.metadata) for item in workloads().values()]


def describe_workload(name):
    from .registry import workloads
    registration = workloads().get(name)
    if registration is not None and "case" in registration.metadata:
        row = dict(registration.metadata)
        row.update(parameter_keys=[], cases=[{'name': row['case'], 'parameters': {}}],
                   input_description='Retained production profile; dimensions are fixed by this authored case.')
    else:
        from .loading import load_workload
        value = load_workload(name)
        row = {'name': value.name, 'family': value.family, 'description': value.description,
               'implementations': list(value.implementations), 'parameter_keys': value.parameter_keys,
               'cases': [{'name': case.name, 'parameters': dict(case.parameters)} for case in value.cases]}
    descriptions = row.pop('implementation_descriptions', {})
    row['implementation_details'] = [
        {**describe_implementation(item), **({'description': descriptions[item]} if item in descriptions else {})}
        for item in row['implementations']]
    return row


def describe_implementation(name):
    """Explain project implementation names from product exits or ReferenceProviders."""
    if name.startswith('intent-v2:'):
        from .exits import product_exits
        target = name.partition(':')[2]
        exits = product_exits()
        spec = exits.get(target) or exits.get(target.split('-', 1)[0])
        if spec is not None:
            return {'name': name, 'kind': 'intent-v2', 'target': target, 'device_kind': spec.device_kind,
                    'description': spec.description or f'IntentDSL V2 exit {target} ({spec.device_kind}).'}
    if name.startswith('reference:'):
        return {'name': name, 'kind': 'reference',
                'description': 'Numerical reference on another execution stack; not a same-device performance baseline.'}
    from .providers import providers
    from_provider = providers().describe_implementation(name)
    if from_provider is not None:
        return from_provider
    return {'name': name, 'kind': 'custom',
            'description': 'User-provided implementation; inspect its workload contract.'}
