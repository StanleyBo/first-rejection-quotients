"""Check order invariance, no-rejection and maximal-sharing boundary cases."""
import random
import benchmark as b

seed = 20899001
data = b.prepare(seed)
cfg = b.c.protocol()
libraries = {
    'original': b.c.gate_specs(cfg),
    'never': [{'id':'never', 'kind':'time', 'time':1000}],
    'same_checkpoint': [{'id':f'reject_{i}', 'kind':'time', 'time':0} for i in range(5)],
}
for name, specs in libraries.items():
    reference = b.evaluate(data, seed, specs, 'direct')[0]
    reversed_specs = list(reversed(specs))
    for method in b.METHODS:
        result = b.evaluate(data, seed, specs, method)
        reordered = b.evaluate(data, seed, reversed_specs, method)
        assert result[0] == reference == reordered[0]
        assert result[1:] == reordered[1:]
        if name == 'never' and method != 'direct':
            assert result[2] == 0
        if name == 'same_checkpoint' and method in ('snapshot_memo','frtc'):
            assert result[2] == 3
    print(name, 'PASS')
print('All boundary and enumeration-order checks passed.')
