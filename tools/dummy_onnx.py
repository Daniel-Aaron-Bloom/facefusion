#!/usr/bin/env python3
"""Writes a dummy ONNX next to each source model: same names/types, zero computation.

The dummy keeps the source's graph inputs, opset imports and output names/types verbatim, but
replaces the graph with one `Identity` per output, each reading an all-zero initializer. Inference
therefore returns zeros without loading real weights - handy for exercising a model pipeline
cheaply. `--shape` rebuilds the named output - or every output, when no name is given - with
exactly these dims; `_` keeps the declared dim.

A `.hash` sidecar (crc32, the format the facefusion downloader validates) is written next to each
output, so a dummy dropped into the models directory counts as downloaded.

    python3 tools/dummy_onnx.py [--shape ...] SOURCE.onnx...   # a trailing `.real` is stripped from the output name
"""
import argparse
import math
import sys
import zlib
from pathlib import Path

# Byte width of one element per ONNX tensor element type (TensorProto.DataType).
ELEMENT_SIZES = {
    1: 4, 2: 1, 3: 1, 4: 2, 5: 2, 6: 4, 7: 8,  # FLOAT, UINT8..INT32, INT64
    9: 1, 10: 2, 11: 8, 12: 4, 13: 8,  # BOOL, FLOAT16, DOUBLE, UINT32, UINT64
    14: 8, 15: 16, 16: 2,  # COMPLEX64, COMPLEX128, BFLOAT16
    20: 1, 22: 1,  # FLOAT8E4M3FN, FLOAT8E5M2
}


def varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def length_delimited(number: int, payload: bytes) -> bytes:
    return varint((number << 3) | 2) + varint(len(payload)) + payload


def varint_field(number: int, value: int) -> bytes:
    return varint((number << 3) | 0) + varint(value)


def read_fields(payload: bytes):
    """Walks a protobuf message, yielding (field number, wire type, value). Values are ints or bytes."""
    i = 0
    end = len(payload)
    while i < end:
        key = 0
        shift = 0
        while True:
            byte = payload[i]
            i += 1
            key |= (byte & 0x7F) << shift
            shift += 7
            if not (byte & 0x80):
                break
        number, wire = key >> 3, key & 7
        if wire == 0:
            value = 0
            shift = 0
            while True:
                byte = payload[i]
                i += 1
                value |= (byte & 0x7F) << shift
                shift += 7
                if not (byte & 0x80):
                    break
            yield number, wire, value
        elif wire == 2:
            length = 0
            shift = 0
            while True:
                byte = payload[i]
                i += 1
                length |= (byte & 0x7F) << shift
                shift += 7
                if not (byte & 0x80):
                    break
            i += length
            yield number, wire, payload[i - length:i]
        elif wire in (1, 5):  # fixed64 / fixed32
            size = 8 if wire == 1 else 4
            yield number, wire, payload[i:i + size]
            i += size
        else:
            raise ValueError(f"unsupported wire type {wire} at byte {i}")


def parse_model(data: bytes):
    """ModelProto -> (ir_version, opset imports, graph), the last three kept as raw bytes."""
    ir_version = 0
    opset_imports = []
    graph = None
    for number, wire, value in read_fields(data):
        if number == 1 and wire == 0:
            ir_version = value
        elif number == 7 and wire == 2:
            graph = value
        elif number == 8 and wire == 2:
            opset_imports.append(value)
    if graph is None:
        raise ValueError("no GraphProto in the source model")
    return ir_version, opset_imports, graph


def parse_graph(graph: bytes):
    """GraphProto -> (graph name, graph inputs, graph outputs), each entry kept as raw bytes."""
    name = b""
    inputs = []
    outputs = []
    for number, wire, value in read_fields(graph):
        if number == 1 and wire == 2:
            pass  # nodes are dropped
        elif number == 2 and wire == 2:
            name = value
        elif number == 11 and wire == 2:
            inputs.append(value)
        elif number == 12 and wire == 2:
            outputs.append(value)
    return name, inputs, outputs


def tensor_info(value_info: bytes):
    """ValueInfoProto -> (name, element type, dims). `None` dims are dynamic (symbolic or unspecified)."""
    name = None
    type_proto = None
    for number, wire, value in read_fields(value_info):
        if number == 1 and wire == 2:
            name = value.decode()
        elif number == 2 and wire == 2:
            type_proto = value
    if name is None or type_proto is None:
        raise ValueError("a graph output has no name or no type")

    tensor = None
    for number, wire, value in read_fields(type_proto):
        if number == 1 and wire == 2:
            tensor = value
        elif number == 1:
            raise ValueError(f"output {name!r} is not a plain tensor")
    if tensor is None:
        raise ValueError(f"output {name!r} is not a plain tensor")

    elem_type = None
    shape = None
    for number, wire, value in read_fields(tensor):
        if number == 1 and wire == 0:
            elem_type = value
        elif number == 2 and wire == 2:
            shape = value
    if elem_type not in ELEMENT_SIZES:
        raise ValueError(f"output {name!r} has element type {elem_type}, which the tool cannot zero")
    if shape is None:
        raise ValueError(f"output {name!r} declares no shape")

    dims = []
    for number, wire, value in read_fields(shape):
        if number != 1:
            continue
        dim = None
        for dim_number, dim_wire, dim_value in read_fields(value):
            if dim_number == 1 and dim_wire == 0:
                dim = dim_value
            elif dim_number == 2:  # symbolic dimension
                dim = None
        dims.append(dim)
    return name, elem_type, dims


def identity_node(zeros: str, output: str, index: int) -> bytes:
    """NodeProto: input (1), output (2), name (3), op_type (4), wrapped as graph field 1."""
    inner = (
        length_delimited(1, zeros.encode())
        + length_delimited(2, output.encode())
        + length_delimited(3, f"dummy_identity_{index}".encode())
        + length_delimited(4, b"Identity")
    )
    return length_delimited(1, inner)


def value_info(name: str, elem_type: int, dims: list[int]) -> bytes:
    """ValueInfoProto: name (1), type (2) = TypeProto{tensor_type (1) = Tensor{elem_type (1), shape (2)}}."""
    shape = b"".join(length_delimited(1, varint_field(1, dim)) for dim in dims)
    tensor = varint_field(1, elem_type) + length_delimited(2, shape)
    return length_delimited(1, name.encode()) + length_delimited(2, length_delimited(1, tensor))


def zero_tensor(name: str, elem_type: int, dims: list[int]) -> bytes:
    """TensorProto: dims (1, packed), data_type (2), name (8), raw_data (9)."""
    size = ELEMENT_SIZES[elem_type] * math.prod(dims)
    return (
        length_delimited(1, b"".join(varint(dim) for dim in dims))
        + varint_field(2, elem_type)
        + length_delimited(8, name.encode())
        + length_delimited(9, bytes(size))
    )


def dummy_model(source: bytes, shapes: dict[str | None, list[int | None]] | None = None) -> bytes:
    ir_version, opset_imports, graph = parse_model(source)
    graph_name, inputs, outputs = parse_graph(graph)
    if not outputs:
        raise ValueError("the source model has no outputs")
    if not inputs:
        raise ValueError("the source model has no inputs")

    named = {name: dims for name, dims in (shapes or {}).items() if name is not None}
    blanket = (shapes or {}).get(None)

    zeros = {}
    nodes = []
    rebuilt = []
    for index, (output_name, elem_type, declared) in enumerate(parsed_outputs(source)):
        override = named.get(output_name, blanket)
        if override is not None and len(override) != len(declared):
            raise ValueError(f"output {output_name!r} has {len(declared)} dims; the override has {len(override)}")
        dims = [declared[i] if value is None else value for i, value in enumerate(override)] if override is not None else declared
        if any(dim is None or dim < 0 for dim in dims):
            raise ValueError(f"output {output_name!r} keeps a dynamic dim; give every position a number with --shape")
        rebuilt.append(value_info(output_name, elem_type, dims))
        key = (elem_type, tuple(dims))
        if key not in zeros:
            zeros_name = f"dummy_zeros_{len(zeros)}"
            if any(b"dummy_zeros_" in raw_input for raw_input in inputs):
                raise ValueError("the source already names a `dummy_zeros_` initializer")
            zeros[key] = (zeros_name, zero_tensor(zeros_name, elem_type, dims))
        nodes.append(identity_node(zeros[key][0], output_name, index))

    # IR >= 4 lets initializers exist without being listed as graph inputs.
    ir_version = max(ir_version, 4)
    graph = (
        b"".join(nodes)
        + length_delimited(2, graph_name)
        + b"".join(length_delimited(5, raw) for _, raw in zeros.values())
        + b"".join(length_delimited(11, raw) for raw in inputs)
        + b"".join(length_delimited(12, raw) for raw in rebuilt)
    )
    opsets = b"".join(length_delimited(8, raw) for raw in opset_imports)
    return varint_field(1, ir_version) + length_delimited(7, graph) + opsets


def parsed_outputs(source: bytes):
    """(name, element type, dims) of every graph output; `None` dims are dynamic."""
    _, _, graph = parse_model(source)
    for raw in parse_graph(graph)[2]:
        yield tensor_info(raw)


def default_output(source: Path) -> Path:
    if source.suffix == ".real":
        return source.with_suffix("")  # foo.onnx.real -> foo.onnx
    return source.with_name(f"{source.stem}.dummy{source.suffix}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write a dummy ONNX (same names/types, zero outputs) next to each source model."
    )
    parser.add_argument("sources", nargs="+", type=Path, help="source `.onnx` models")
    parser.add_argument(
        "--shape",
        action="append",
        default=None,
        metavar="[NAME=]D1,D2,...",
        help="rebuild the named output - or every output, when no name is given - with exactly "
        "these dims; `_` keeps the declared dim (repeatable)",
    )
    args = parser.parse_args()

    shapes: dict[str | None, list[int | None]] = {}
    for text in args.shape or []:
        name, sep, dims = text.partition("=")
        if not sep:  # no `=`: the whole text is the dims, applying to every output
            name, dims = None, name
        values: list[int | None] = []
        for part in dims.split(","):
            part = part.strip()
            if part == "_":
                values.append(None)  # keep the declared dim
            elif part:
                try:
                    value = int(part)
                except ValueError:
                    parser.error(f"cannot parse dim {part!r} in {text!r}")
                if value < 0:
                    parser.error(f"dims must be 0 or more: {text!r}")
                values.append(value)
            else:
                parser.error(f"empty dim in {text!r}")
        if not values:
            parser.error(f"no dims in {text!r}")
        shapes[(name.strip() if name is not None else None) or None] = values

    for source in args.sources:
        if source.suffix not in (".onnx",) and source.suffixes[-2:] != [".onnx", ".real"]:
            print(f"skipping {source}: not an `.onnx` model")
            continue
        output = default_output(source)
        data = dummy_model(source.read_bytes(), shapes)
        output.write_bytes(data)
        crc = f"{zlib.crc32(data):08x}"
        output.with_suffix(".hash").write_text(crc)
        print(f"{output}: {len(data)} bytes, crc32 {crc}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        sys.exit(f"error: {error}")
