#include "set_ops.h"

void union_with_single_element(const FlatSet &a, int b, FlatSet &out) {
    // result = a union {b}; FlatSet keeps elements sorted and unique.
    out.clear();
    for (int value : a) {
        out.insert(value);
    }
    out.insert(b);
}
