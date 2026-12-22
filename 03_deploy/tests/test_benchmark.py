from scripts.benchmark import choose


def row(f1, median):
    return {"macro_f1": f1, "median_ms": median}


def test_fastest_within_the_limit_wins():
    assert choose({"torch": row(0.82, 700), "onnx": row(0.82, 400), "onnx-int8": row(0.811, 200)}) == "onnx-int8"


def test_fast_but_worse_is_not_chosen():
    assert choose({"torch": row(0.82, 700), "onnx": row(0.82, 400), "onnx-int8": row(0.80, 200)}) == "onnx"


def test_slower_options_leave_torch():
    assert choose({"torch": row(0.82, 700), "onnx": row(0.83, 900), "onnx-int8": row(0.70, 100)}) == "torch"


def test_drop_of_exactly_the_limit_is_allowed():
    assert choose({"torch": row(0.82, 700), "onnx": row(0.81, 400)}) == "onnx"
