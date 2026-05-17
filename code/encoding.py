import math
import numpy as np


def bits_per_coefficient(bound):
    return int(math.ceil(math.log2(2 * bound + 1)))


def int_to_bits(z, m):
    return [(z >> i) & 1 for i in range(m)]


def bits_to_int(bits):
    out = 0
    for i, b in enumerate(bits):
        out += int(b) << i
    return out


def values_to_bitstring(values, bound):
    m = bits_per_coefficient(bound)
    bits = []

    for x in values:
        z = int(x) + bound

        if not (0 <= z <= 2 * bound):
            raise ValueError("value outside encoding range.")

        bits.extend(int_to_bits(z, m))

    return "".join(str(b) for b in bits)[::-1]


def bitstring_to_values(bitstring, rank, bound):
    m = bits_per_coefficient(bound)
    bits = [int(ch) for ch in bitstring[::-1]]

    values = []
    valid = True

    for i in range(rank):
        block = bits[i * m:(i + 1) * m]
        z = bits_to_int(block)

        if z <= 2 * bound:
            values.append(z - bound)
        else:
            values.append(0)
            valid = False

    return np.array(values, dtype=np.int64), valid
