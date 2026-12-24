"""When fresh resampling still estimates the recovery value.

A passive gate need not write a hidden coordinate. If its rejection rule
depends on that coordinate, the recovery value at a rejected checkpoint is
the expectation conditional on rejection. Redrawing the coordinate from
its prior estimates a different number. Resampling remains valid when the
restored key fixes that conditional law and only later noise is redrawn.
"""

def recover(bit):
    return 1.0 if bit else 0.0

def main():
    bits = (0, 1)
    # The gate reads the bit and rejects only when it is 1. Physical state
    # is the same either way; the gate does not modify it.
    rejected = [b for b in bits if b == 1]
    conditional = sum(recover(b) for b in rejected) / len(rejected)
    unconditional = sum(recover(b) for b in bits) / len(bits)
    assert conditional == 1.0
    assert unconditional == 0.5
    # Keeping the realized bit and resampling only later action noise
    # targets the conditional value.
    retained = [recover(b) for b in rejected]
    assert sum(retained) / len(retained) == conditional
    # Seeing only the physical state and redrawing the bit from the prior
    # targets the unconditional value.
    redrawn = [recover(b) for b in bits]
    assert abs(sum(redrawn) / len(redrawn) - conditional) == 0.5
    # If the gate ignores the bit, rejection does not filter it, and a
    # prior redraw is the correct expectation.
    unfiltered = [b for b in bits if True]
    assert sum(recover(b) for b in unfiltered) / len(unfiltered) == unconditional
    print("resampling condition passed", {"conditional": conditional, "unconditional": unconditional})

if __name__ == "__main__":
    main()
