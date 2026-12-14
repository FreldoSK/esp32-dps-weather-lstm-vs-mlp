"""Bit-exact numpy port of the TFLite Micro int8 kernels used by the DPS LSTM model.

Why: the desktop TFLite interpreter has its own integer LSTM kernel (different sigmoid/tanh, different
rescaling, h state reset to 0 instead of its zero point), so it does not give the same int8 outputs as
TFLite Micro on the ESP32. The server must predict exactly what the sensor predicts, so it runs this
port of the TFLM reference code (esp-tflite-micro, managed_components of firmware/) instead.

Ported (TFLM build without TFLITE_SINGLE_ROUNDING -> gemmlowp "double rounding"):
  UNIDIRECTIONAL_SEQUENCE_LSTM  kernels/unidirectional_sequence_lstm.cc, lstm_eval.h, lstm_eval_common.cc
                                (8x8->16: int8 activations/weights, int16 cell, int32 bias)
  FULLY_CONNECTED               reference_integer_ops::FullyConnected[PerChannel]; on the ESP32-S3 this is
                                esp-nn (bit-exact unless CONFIG_NN_SKIP_NUDGE)
  STRIDED_SLICE                 plain indexing
  PAD / RESHAPE                 plain numpy (int8 PAD fills with the output zero point, kernels/pad.cc)
  CONV_2D                       reference_integer_ops::ConvPerChannel (CNN-LSTM front end); on the ESP32-S3
                                esp-nn, same rounding as FULLY_CONNECTED
  QUANTIZE / DEQUANTIZE         skipped: predict() takes the int8 model input and returns the int8 output
                                (dps_live feeds exactly representable floats, so QUANTIZE is the identity)

Only depends on numpy + the TFLite flatbuffer schema (ai_edge_litert or tensorflow), no interpreter.
Every op works on a leading batch axis, so many windows can be evaluated in one call.
"""
import math

import numpy as np

try:
    from ai_edge_litert import schema_py_generated as fb
except ImportError:                                       # pragma: no cover
    from tensorflow.lite.python import schema_py_generated as fb

I8, I16 = (-128, 127), (-32768, 32767)

# kernels/internal/common.h: sigmoid(i/24) in 0.16, shared by int16 Logistic and Tanh
SIGMOID_LUT = np.array([
    32768, 33451, 34133, 34813, 35493, 36169, 36843, 37513, 38180, 38841, 39498,
    40149, 40794, 41432, 42064, 42688, 43304, 43912, 44511, 45102, 45683, 46255,
    46817, 47369, 47911, 48443, 48964, 49475, 49975, 50464, 50942, 51409, 51865,
    52311, 52745, 53169, 53581, 53983, 54374, 54755, 55125, 55485, 55834, 56174,
    56503, 56823, 57133, 57433, 57724, 58007, 58280, 58544, 58800, 59048, 59288,
    59519, 59743, 59959, 60168, 60370, 60565, 60753, 60935, 61110, 61279, 61441,
    61599, 61750, 61896, 62036, 62172, 62302, 62428, 62549, 62666, 62778, 62886,
    62990, 63090, 63186, 63279, 63368, 63454, 63536, 63615, 63691, 63765, 63835,
    63903, 63968, 64030, 64090, 64148, 64204, 64257, 64308, 64357, 64405, 64450,
    64494, 64536, 64576, 64614, 64652, 64687, 64721, 64754, 64786, 64816, 64845,
    64873, 64900, 64926, 64950, 64974, 64997, 65019, 65039, 65060, 65079, 65097,
    65115, 65132, 65149, 65164, 65179, 65194, 65208, 65221, 65234, 65246, 65258,
    65269, 65280, 65291, 65301, 65310, 65319, 65328, 65337, 65345, 65352, 65360,
    65367, 65374, 65381, 65387, 65393, 65399, 65404, 65410, 65415, 65420, 65425,
    65429, 65433, 65438, 65442, 65445, 65449, 65453, 65456, 65459, 65462, 65465,
    65468, 65471, 65474, 65476, 65479, 65481, 65483, 65485, 65488, 65489, 65491,
    65493, 65495, 65497, 65498, 65500, 65501, 65503, 65504, 65505, 65507, 65508,
    65509, 65510, 65511, 65512, 65513, 65514, 65515, 65516, 65517, 65517, 65518,
    65519, 65520, 65520, 65521, 65522, 65522, 65523, 65523, 65524, 65524, 65525,
    65525, 65526, 65526, 65526, 65527, 65527, 65528, 65528, 65528, 65529, 65529,
    65529, 65529, 65530, 65530, 65530, 65530, 65531, 65531, 65531, 65531, 65531,
    65532, 65532, 65532, 65532, 65532, 65532, 65533, 65533, 65533, 65533, 65533,
    65533, 65533, 65533, 65534, 65534, 65534, 65534, 65534, 65534, 65534, 65534,
    65534, 65534, 65535], np.int64)


# ------------------------------------------------------------------ fixed-point helpers (int64 arrays)
def tflite_round(x):
    """TfLiteRound / std::round: half away from zero."""
    return math.copysign(math.floor(abs(x) + 0.5), x)


def quantize_multiplier(m):
    """quantization_util.cc QuantizeMultiplier: double -> (Q0.31 int32, shift)."""
    if m == 0.0:
        return 0, 0
    q, shift = math.frexp(m)
    q_fixed = int(tflite_round(q * (1 << 31)))
    assert q_fixed <= 1 << 31
    if q_fixed == 1 << 31:
        q_fixed //= 2
        shift += 1
    if shift < -31:
        return 0, 0
    return q_fixed, shift


def _srdhm(a, b):
    """gemmlowp SaturatingRoundingDoublingHighMul (int32 x int32 -> high 32 bits, rounded)."""
    ab = a * np.int64(b)
    nudge = np.where(ab >= 0, 1 << 30, 1 - (1 << 30))
    v = ab + nudge
    r = np.where(v >= 0, v >> 31, -((-v) >> 31))          # C++ '/': truncate toward zero
    return np.where((a == -2**31) & (b == -2**31), 2**31 - 1, r)


def _rdbpot(x, e):
    """gemmlowp RoundingDivideByPOT (round half away from zero)."""
    mask = (1 << e) - 1
    thr = (mask >> 1) + (x < 0)
    return (x >> e) + ((x & mask) > thr)


def mbqm(x, mult, shift):
    """common.cc MultiplyByQuantizedMultiplier(int32 x, ...) -- double-rounding variant.
    mult/shift may be arrays (per-channel), broadcast against the last axis of x."""
    x = np.asarray(x, np.int64)
    mult, shift = np.asarray(mult, np.int64), np.asarray(shift, np.int64)
    left, right = np.maximum(shift, 0), np.maximum(-shift, 0)
    y = _srdhm((x << left).astype(np.int32).astype(np.int64), mult)  # x * (1 << left) in int32
    if right.ndim == 0:
        return _rdbpot(y, int(right))
    mask = (np.int64(1) << right) - 1
    thr = (mask >> 1) + (y < 0)
    return (y >> right) + ((y & mask) > thr)


def _clip(x, rng):
    return np.clip(x, rng[0], rng[1])


# ------------------------------------------------------------------ int16 nonlinearities (LUT based)
def logistic16(x):
    """reference_integer_ops::Logistic(int16) as called by the LSTM: Q3.12 in -> Q0.15 out."""
    v = np.asarray(x, np.int64) * 3                      # input_multiplier 0 -> 3, shift 0
    a = np.abs(v)
    uh = a >> 9
    i = np.minimum(uh, 254)
    ua, ub = SIGMOID_LUT[i], SIGMOID_LUT[i + 1]
    r = np.where(uh >= 255, 0x7FFF << 10, (ua << 9) + (a & 0x1FF) * (ub - ua))
    r = np.where(v >= 0, r + (1 << 9), (1 << 25) - r + (1 << 9) - 1)
    return (r >> 10).astype(np.int16)


def tanh16(x, input_multiplier, input_left_shift):
    """reference_integer_ops::Tanh(int16, multiplier, left_shift) -> Q0.15 out."""
    if input_multiplier == 0:                            # power of two case
        input_multiplier, input_left_shift = 3 << input_left_shift, 0
    rnd = 1 << (input_left_shift - 1) if input_left_shift > 0 else 0
    v = (np.asarray(x, np.int64) * input_multiplier + rnd) >> input_left_shift
    a = np.abs(v)
    uh = a >> 8
    i = np.minimum(uh, 254)
    ua, ub = SIGMOID_LUT[i], SIGMOID_LUT[i + 1]
    r = np.where(uh >= 255, 0xFFFF << 8, (ua << 8) + (a & 0xFF) * (ub - ua))
    r = np.where(v >= 0, r - (1 << 23) + (1 << 7), -r + (1 << 23) + (1 << 7) - 1)
    return (r >> 8).astype(np.int16)


def lstm_tanh(x, cell_state_scale_power):
    """lstm_eval_common.cc lstm_internal::Tanh."""
    shift, mult = 15 + cell_state_scale_power - 3, 0
    if shift < 0:
        shift, mult = -shift, 3
    return tanh16(x, mult, shift)


# ------------------------------------------------------------------ flatbuffer model
class Tensor:
    def __init__(self, model, t):
        self.name = t.Name().decode()
        self.type = t.Type()
        self.shape = tuple(int(d) for d in t.ShapeAsNumpy()) if t.ShapeLength() else ()
        self.is_variable = t.IsVariable()
        q = t.Quantization()
        self.scale = q.ScaleAsNumpy().astype(np.float32) if q is not None and q.ScaleLength() else None
        self.zp = q.ZeroPointAsNumpy().astype(np.int64) if q is not None and q.ZeroPointLength() else None
        buf = model.Buffers(t.Buffer())
        raw = buf.DataAsNumpy() if buf is not None and buf.DataLength() else None
        dt = {fb.TensorType.INT8: np.int8, fb.TensorType.INT16: np.int16, fb.TensorType.INT32: np.int32,
              fb.TensorType.INT64: np.int64, fb.TensorType.FLOAT32: np.float32}.get(self.type)
        self.data = None if raw is None or dt is None else np.frombuffer(raw.tobytes(), dt).reshape(self.shape)

    @property
    def s(self):                                         # per-tensor scale (float32 like TfLiteTensor.params)
        return float(self.scale[0])

    @property
    def z(self):
        return int(self.zp[0]) if self.zp is not None else 0


def _opname(code):
    return {v: k for k, v in vars(fb.BuiltinOperator).items() if not k.startswith("_")}.get(code, str(code))


class Op:
    def __init__(self, model, o):
        oc = model.OperatorCodes(o.OpcodeIndex())
        self.code = max(oc.BuiltinCode(), oc.DeprecatedBuiltinCode())
        self.name = _opname(self.code)
        self.inputs = [int(i) for i in o.InputsAsNumpy()] if o.InputsLength() else []
        self.outputs = [int(i) for i in o.OutputsAsNumpy()] if o.OutputsLength() else []
        self.opts = None
        cls = {fb.BuiltinOptions.UnidirectionalSequenceLSTMOptions: fb.UnidirectionalSequenceLSTMOptions,
               fb.BuiltinOptions.FullyConnectedOptions: fb.FullyConnectedOptions,
               fb.BuiltinOptions.StridedSliceOptions: fb.StridedSliceOptions,
               fb.BuiltinOptions.Conv2DOptions: fb.Conv2DOptions}.get(o.BuiltinOptionsType())
        if cls is not None:
            tab = o.BuiltinOptions()
            self.opts = cls()
            self.opts.Init(tab.Bytes, tab.Pos)


# ------------------------------------------------------------------ ops
class LstmOp:
    """UNIDIRECTIONAL_SEQUENCE_LSTM, integer 8x8->16 path of TFLM (Prepare + Eval)."""

    def __init__(self, op, T):
        g = lambda i: T[op.inputs[i]] if op.inputs[i] >= 0 else None
        o = op.opts
        assert o.FusedActivationFunction() == fb.ActivationFunctionType.TANH, "cell gate must be tanh"
        for i in (9, 10, 11, 16, 17, 20, 21, 22, 23):      # peephole / projection / layer norm
            assert i >= len(op.inputs) or op.inputs[i] < 0, f"LSTM variant tensor {i} not supported"
        self.time_major = bool(o.TimeMajor())
        x, h, c = g(0), g(18), g(19)
        assert x.type == fb.TensorType.INT8 and c.type == fb.TensorType.INT16, "only int8 act / int16 cell"
        self.x_zp, self.h_zp, self.h_scale = x.z, h.z, h.s
        nl_in = np.float32(2.0 ** -12)                     # FC output = sigmoid/tanh input, Q3.12
        nl_out = np.float32(2.0 ** -15)                    # sigmoid/tanh output, Q0.15

        def fc(inp, w, bias):
            for t in (w,) + ((bias,) if bias is not None else ()):
                assert t.scale is not None and len(t.scale) == 1, "LSTM weights must be per-tensor"
            m, s = quantize_multiplier(float(inp.s) * float(w.s) / float(nl_in))
            return (w.data.astype(np.int64), None if bias is None else bias.data.astype(np.int64),
                    -inp.z, m, s)

        # gate order in TFLM LstmStep: forget, input, cell, output; input tensors 1..8, biases 12..15.
        # The 4 gates are independent until the cell update, so their FCs are stacked into one matmul
        # (each gate keeps its own multiplier; every FC is clipped to int16 on its own, as in TFLM).
        idx = [(2, 6, 13), (1, 5, 12), (3, 7, 14), (4, 8, 15)]
        px = [fc(x, g(a), g(c_)) for a, _, c_ in idx]
        ph = [fc(h, g(b), None) for _, b, _ in idx]
        S = h.shape[-1]
        rep = lambda v: np.repeat(np.array(v, np.int64), S)
        self.wx, self.bx = np.concatenate([p[0] for p in px]), np.concatenate([p[1] for p in px])
        self.wh = np.concatenate([p[0] for p in ph])
        self.mx, self.sx = rep([p[3] for p in px]), rep([p[4] for p in px])
        self.mh, self.sh = rep([p[3] for p in ph]), rep([p[4] for p in ph])
        self.x_off, self.h_off = px[0][2], ph[0][2]

        cs = c.s
        l2 = math.log(np.float32(cs)) * (1.0 / math.log(2.0))   # CheckedLog2 (float math in TFLM)
        self.cs_pow = int(tflite_round(np.float32(l2)))
        clip = float(o.CellClip())
        self.cell_clip = clip
        self.q_clip = int(min(max(clip / float(cs), -32768.0), 32767.0))   # static_cast<int16_t>

        def mulp(s1, s2, so):
            return quantize_multiplier(float(s1) * float(s2) / float(so))

        self.m_fc = mulp(nl_out, cs, cs)                  # forget x cell -> cell
        self.m_ig = mulp(nl_out, nl_out, cs)              # input x cell gate -> cell
        self.m_oh = mulp(nl_out, nl_out, h.s)             # tanh(c) x output -> hidden (int8, zp)
        self.state_dim = h.shape[-1]
        self.out = op.outputs[0]
        self.inp = op.inputs[0]

    def __call__(self, x):
        if self.time_major:
            x = np.swapaxes(x, 0, 1)
        B, steps = x.shape[0], x.shape[1]
        S = self.state_dim
        h = np.full((B, S), self.h_zp, np.int64)          # MicroInterpreter::Reset(): int8 state = zp
        c = np.zeros((B, S), np.int64)
        out = np.empty((B, steps, S), np.int8)
        # input FCs of all steps at once (they do not depend on the state)
        ax = _clip(mbqm((x.astype(np.int64) + self.x_off) @ self.wx.T + self.bx, self.mx, self.sx), I16)
        for t in range(steps):
            ah = _clip(mbqm((h + self.h_off) @ self.wh.T, self.mh, self.sh), I16)
            a = _clip(ax[:, t] + ah, I16)                 # AddElementWise (saturating int16)
            sg = logistic16(a).astype(np.int64)            # forget, input, (cell), output
            f, i, o = sg[:, :S], sg[:, S:2 * S], sg[:, 3 * S:]
            g = lstm_tanh(a[:, 2 * S:3 * S], -12).astype(np.int64)
            c = _clip(mbqm(f * c, *self.m_fc), I16)
            c = _clip(c + _clip(mbqm(i * g, *self.m_ig), I16), I16)
            if self.cell_clip > 0:
                c = np.clip(c, -self.q_clip, self.q_clip)
            th = lstm_tanh(c, self.cs_pow).astype(np.int64)
            h = _clip(mbqm(th * o, *self.m_oh) + self.h_zp, I8)
            out[:, t] = h
        return np.swapaxes(out, 0, 1) if self.time_major else out


class FcOp:
    """FULLY_CONNECTED int8 -> int8 (per-tensor or per-channel weights), int32 bias."""

    def __init__(self, op, T):
        x, w = T[op.inputs[0]], T[op.inputs[1]]
        b = T[op.inputs[2]] if len(op.inputs) > 2 and op.inputs[2] >= 0 else None
        y = T[op.outputs[0]]
        assert x.type == w.type == y.type == fb.TensorType.INT8, "only int8 FC"
        self.w = w.data.astype(np.int64)
        self.b = None if b is None else b.data.astype(np.int64)
        ms = [quantize_multiplier(float(x.s) * float(ws) / float(y.s)) for ws in w.scale]
        self.m = np.array([m for m, _ in ms], np.int64)
        self.s = np.array([s for _, s in ms], np.int64)
        if len(ms) == 1:
            self.m, self.s = int(self.m[0]), int(self.s[0])
        self.in_off, self.w_off, self.out_off = -x.z, -(int(w.zp[0]) if w.zp is not None else 0), y.z
        act = op.opts.FusedActivationFunction()
        lo, hi = I8
        if act == fb.ActivationFunctionType.RELU:
            lo = max(lo, y.z)
        elif act == fb.ActivationFunctionType.RELU6:
            lo, hi = max(lo, y.z), min(hi, y.z + int(tflite_round(6.0 / y.s)))
        elif act != fb.ActivationFunctionType.NONE:
            raise NotImplementedError(f"FC activation {act}")
        self.rng = (lo, hi)
        self.out_shape = y.shape

    def __call__(self, x):
        B = x.shape[0]
        acc = (x.reshape(B, -1, self.w.shape[1]).astype(np.int64) + self.in_off) @ (self.w + self.w_off).T
        if self.b is not None:
            acc = acc + self.b
        y = _clip(mbqm(acc, self.m, self.s) + self.out_off, self.rng).astype(np.int8)
        return y.reshape((B,) + self.out_shape[1:]) if len(self.out_shape) > 1 else y.reshape(B, -1)


class StridedSliceOp:
    def __init__(self, op, T):
        o = op.opts
        assert o.EllipsisMask() == 0 and o.NewAxisMask() == 0, "ellipsis/new_axis not supported"
        self.begin, self.end, self.strides = (T[i].data.astype(int) for i in op.inputs[1:4])
        self.bm, self.em, self.sm = o.BeginMask(), o.EndMask(), o.ShrinkAxisMask()
        self.offset = bool(o.Offset()) if hasattr(o, "Offset") else False

    def __call__(self, x):
        # axis 0 of the model is the batch (size 1); our arrays use it for the window batch -> keep it whole
        idx = [slice(None)]
        for a in range(1, len(self.begin)):
            b, e, s = int(self.begin[a]), int(self.end[a]), int(self.strides[a])
            if self.offset:
                e = b + e
            if self.sm >> a & 1:
                idx.append(b)
                continue
            idx.append(slice(None if self.bm >> a & 1 else b, None if self.em >> a & 1 else e, s))
        return x[tuple(idx)]


def _act_range(act, y):
    lo, hi = I8
    if act == fb.ActivationFunctionType.RELU:
        lo = max(lo, y.z)
    elif act == fb.ActivationFunctionType.RELU6:
        lo, hi = max(lo, y.z), min(hi, y.z + int(tflite_round(6.0 / y.s)))
    elif act != fb.ActivationFunctionType.NONE:
        raise NotImplementedError(f"activation {act}")
    return lo, hi


class PadOp:
    def __init__(self, op, T):
        self.pads = T[op.inputs[1]].data.astype(int)          # [rank, 2]
        y = T[op.outputs[0]]
        if len(op.inputs) > 2 and op.inputs[2] >= 0 and T[op.inputs[2]].data is not None:
            self.value = int(T[op.inputs[2]].data.reshape(-1)[0])
        else:
            self.value = y.z

    def __call__(self, x):
        pads = [(0, 0)] + [tuple(p) for p in self.pads[1:]]    # axis 0 = window batch
        return np.pad(x, pads, constant_values=self.value).astype(np.int8)


class ReshapeOp:
    def __init__(self, op, T):
        self.shape = T[op.outputs[0]].shape

    def __call__(self, x):
        return x.reshape((x.shape[0],) + tuple(self.shape[1:]))


class Conv2DOp:
    """CONV_2D int8, per-channel weights [OC, KH, KW, IC], int32 bias, NHWC, no dilation."""

    def __init__(self, op, T):
        x, w = T[op.inputs[0]], T[op.inputs[1]]
        b = T[op.inputs[2]] if len(op.inputs) > 2 and op.inputs[2] >= 0 else None
        y = T[op.outputs[0]]
        assert x.type == w.type == y.type == fb.TensorType.INT8, "only int8 conv"
        o = op.opts
        assert o.DilationHFactor() == 1 and o.DilationWFactor() == 1, "dilation not supported"
        assert o.Padding() == fb.Padding.VALID or (w.shape[1] == 1 and w.shape[2] == 1), "only VALID padding"
        self.sh, self.sw = o.StrideH(), o.StrideW()
        self.w = w.data.astype(np.int64)
        self.b = None if b is None else b.data.astype(np.int64)
        scales = w.scale if len(w.scale) == w.shape[0] else np.repeat(w.scale, w.shape[0])
        ms = [quantize_multiplier(float(x.s) * float(ws) / float(y.s)) for ws in scales]
        self.m = np.array([m for m, _ in ms], np.int64)
        self.s = np.array([s for _, s in ms], np.int64)
        self.in_off, self.out_off = -x.z, y.z
        self.rng = _act_range(o.FusedActivationFunction(), y)

    def __call__(self, x):
        x = x.astype(np.int64) + self.in_off
        OC, KH, KW, IC = self.w.shape
        B, H, W, C = x.shape
        oh, ow = (H - KH) // self.sh + 1, (W - KW) // self.sw + 1
        acc = np.zeros((B, oh, ow, OC), np.int64)
        for i in range(KH):
            for j in range(KW):
                patch = x[:, i:i + self.sh * (oh - 1) + 1:self.sh, j:j + self.sw * (ow - 1) + 1:self.sw, :]
                acc += patch @ self.w[:, i, j, :].T
        if self.b is not None:
            acc = acc + self.b
        return _clip(mbqm(acc, self.m, self.s) + self.out_off, self.rng).astype(np.int8)


# ------------------------------------------------------------------ model
class Model:
    """int8 graph of a .tflite file; predict(q) maps the int8 model input to the int8 model output."""

    KERNELS = {"UNIDIRECTIONAL_SEQUENCE_LSTM": LstmOp, "FULLY_CONNECTED": FcOp, "STRIDED_SLICE": StridedSliceOp,
               "PAD": PadOp, "RESHAPE": ReshapeOp, "CONV_2D": Conv2DOp}

    def __init__(self, path):
        data = bytearray(open(path, "rb").read())
        m = fb.Model.GetRootAs(data, 0)
        assert m.SubgraphsLength() == 1, "one subgraph expected"
        sg = m.Subgraphs(0)
        self.tensors = [Tensor(m, sg.Tensors(i)) for i in range(sg.TensorsLength())]
        ops = [Op(m, sg.Operators(i)) for i in range(sg.OperatorsLength())]
        self.op_names = [o.name for o in ops]
        T = self.tensors
        inp, out = int(sg.InputsAsNumpy()[0]), int(sg.OutputsAsNumpy()[0])
        if ops and ops[0].name == "QUANTIZE" and ops[0].inputs[0] == inp:
            inp, ops = ops[0].outputs[0], ops[1:]
        if ops and ops[-1].name == "DEQUANTIZE" and ops[-1].outputs[0] == out:
            out, ops = ops[-1].inputs[0], ops[:-1]
        self.inp, self.out = inp, out
        self.in_scale, self.in_zp = T[inp].s, T[inp].z
        self.out_scale, self.out_zp = T[out].s, T[out].z
        self.in_shape = T[inp].shape
        self.ops = []
        for o in ops:
            if o.name not in self.KERNELS:
                raise NotImplementedError(f"op {o.name} not ported")
            self.ops.append((self.KERNELS[o.name](o, T), o.inputs[0], o.outputs[0]))

    def predict(self, q):
        """q: int8 [B, *in_shape[1:]] (or one window in_shape[1:]) -> int8 [B, out...]."""
        q = np.asarray(q)
        single = q.ndim == len(self.in_shape) - 1
        if single:
            q = q[None]
        assert q.shape[1:] == self.in_shape[1:], f"input shape {q.shape[1:]} != {self.in_shape[1:]}"
        vals = {self.inp: q.astype(np.int8)}
        for k, i, o in self.ops:
            vals[o] = k(vals[i])
        y = vals[self.out]
        return y[0] if single else y
