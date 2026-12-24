/* pbext - deep-learning kernel-launch stubs for interpreter benchmarking.
 *
 * One source, three ABIs (see harness/build.py):
 *   (default)                     full version-specific C-API, direct struct access
 *   -DPy_LIMITED_API=0x030C0000   abi3  (PEP 384/697; PyInit_ multi-phase init)
 *   -DPy_TARGET_ABI3T=0x030F0000  abi3t (PEP 803/793; opaque PyObject, PyModExport_)
 *
 * No kernel does real math.  Each op folds every argument it received into a
 * 64-bit fingerprint carried by the result, so a dropped, reordered or
 * mis-parsed call changes the digest the harness checks.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef PBNAME
#define PBNAME _pbext
#endif
#define STR_(x) #x
#define STR(x) STR_(x)
#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)

#if defined(Py_LIMITED_API) || defined(Py_TARGET_ABI3T)
#define PB_LIMITED 1
#else
#define PB_LIMITED 0
#endif

#ifndef Py_BEGIN_CRITICAL_SECTION
#define Py_BEGIN_CRITICAL_SECTION(op) {
#define Py_END_CRITICAL_SECTION() }
#endif

#define MAXDIM 4
#define RING 64

static inline uint64_t mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h *= 0xff51afd7ed558ccdULL;
    return h ^ (h >> 32);
}

/* ---- storage: natively refcounted, like c10::StorageImpl ---- */
typedef struct {
    int64_t rc;
    Py_ssize_t nbytes;
    unsigned char data[];
} Storage;

static Storage *storage_new(Py_ssize_t n) {
    Storage *s = malloc(sizeof(Storage) + (size_t)n);
    if (s) { s->rc = 1; s->nbytes = n; }
    return s;
}
static void storage_ref(Storage *s) { __atomic_add_fetch(&s->rc, 1, __ATOMIC_RELAXED); }
static void storage_unref(Storage *s) {
    if (s && __atomic_sub_fetch(&s->rc, 1, __ATOMIC_ACQ_REL) == 0) free(s);
}

typedef struct {
    uint64_t fp;
    Storage *st;
    int ndim;
    Py_ssize_t offset, shape[MAXDIM], strides[MAXDIM]; /* strides in bytes, items are 4-byte */
} TensorData;

typedef struct {
    PyObject *ring[RING]; /* pins in-flight operands, like a CUDA stream */
    uint64_t launched;
} StreamData;

typedef struct { PyObject *TensorType, *StreamType, *BufErr; } ModState;

#if PB_LIMITED
#define TDATA(st, o) ((TensorData *)PyObject_GetTypeData((o), (PyTypeObject *)(st)->TensorType))
#define SDATA(st, o) ((StreamData *)PyObject_GetTypeData((o), (PyTypeObject *)(st)->StreamType))
#define T_BASIC (-(int)sizeof(TensorData))
#define S_BASIC (-(int)sizeof(StreamData))
#else
typedef struct { PyObject_HEAD TensorData d; } TensorObj;
typedef struct { PyObject_HEAD StreamData d; } StreamObj;
#define TDATA(st, o) (&((TensorObj *)(o))->d)
#define SDATA(st, o) (&((StreamObj *)(o))->d)
#define T_BASIC ((int)sizeof(TensorObj))
#define S_BASIC ((int)sizeof(StreamObj))
#endif

/* The benchmark never uses sub-interpreters, so a process-global state pointer
 * keeps the type slots (which get no module argument) simple. */
static ModState G;
#define IS_TENSOR(o) PyObject_TypeCheck((o), (PyTypeObject *)G.TensorType)

static PyObject *alloc_obj(PyObject *type) {
    allocfunc f = (allocfunc)PyType_GetSlot((PyTypeObject *)type, Py_tp_alloc);
    return f((PyTypeObject *)type, 0);
}

static PyObject *tensor_make(uint64_t fp, Storage *st, int ndim, const Py_ssize_t *shape) {
    PyObject *o = alloc_obj(G.TensorType);
    if (!o) { storage_unref(st); return NULL; }
    TensorData *t = TDATA(&G, o);
    t->fp = fp; t->st = st; t->ndim = ndim; t->offset = 0;
    Py_ssize_t s = 4;
    for (int i = ndim - 1; i >= 0; i--) { t->shape[i] = shape[i]; t->strides[i] = s; s *= shape[i]; }
    return o;
}

static int parse_shape(PyObject *o, Py_ssize_t *shape) {
    if (!PyTuple_Check(o)) { PyErr_SetString(PyExc_TypeError, "shape must be a tuple"); return -1; }
    Py_ssize_t n = PyTuple_Size(o);
    if (n > MAXDIM) { PyErr_SetString(PyExc_ValueError, "too many dims"); return -1; }
    for (Py_ssize_t i = 0; i < n; i++) {
        shape[i] = PyLong_AsSsize_t(PyTuple_GetItem(o, i));
        if (shape[i] < 0) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "negative dim");
            return -1;
        }
    }
    return (int)n;
}

/* ---- Tensor ---- */
static PyObject *tensor_new(PyTypeObject *type, PyObject *args, PyObject *kw) {
    static char *kwl[] = {"shape", "seed", NULL};
    PyObject *shp; unsigned long long seed = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kw, "O|K", kwl, &shp, &seed)) return NULL;
    Py_ssize_t shape[MAXDIM];
    int nd = parse_shape(shp, shape);
    if (nd < 0) return NULL;
    Py_ssize_t n = 1;
    for (int i = 0; i < nd; i++) {
        if (shape[i] && n > ((Py_ssize_t)1 << 30) / shape[i]) return PyErr_NoMemory();
        n *= shape[i];
    }
    Storage *st = storage_new(n * 4);
    if (!st) return PyErr_NoMemory();
    uint32_t *p = (uint32_t *)st->data, x = (uint32_t)seed | 1u;
    for (Py_ssize_t i = 0; i < n; i++) { x = x * 1664525u + 1013904223u; p[i] = x; }
    allocfunc f = (allocfunc)PyType_GetSlot(type, Py_tp_alloc);
    PyObject *o = f(type, 0);
    if (!o) { storage_unref(st); return NULL; }
    TensorData *t = TDATA(&G, o);
    t->fp = mix(seed, (uint64_t)n); t->st = st; t->ndim = nd; t->offset = 0;
    Py_ssize_t s = 4;
    for (int i = nd - 1; i >= 0; i--) { t->shape[i] = shape[i]; t->strides[i] = s; s *= shape[i]; }
    return o;
}

static void tensor_dealloc(PyObject *o) {
    PyTypeObject *tp = Py_TYPE(o);
    storage_unref(TDATA(&G, o)->st);
    freefunc f = (freefunc)PyType_GetSlot(tp, Py_tp_free);
    f(o);
    Py_DECREF(tp);
}

static PyObject *tensor_get_shape(PyObject *o, void *c) {
    TensorData *t = TDATA(&G, o);
    PyObject *r = PyTuple_New(t->ndim);
    if (!r) return NULL;
    for (int i = 0; i < t->ndim; i++) {
        PyObject *v = PyLong_FromSsize_t(t->shape[i]);
        if (!v) { Py_DECREF(r); return NULL; }
        PyTuple_SetItem(r, i, v);
    }
    return r;
}
static PyObject *tensor_get_fp(PyObject *o, void *c) { return PyLong_FromUnsignedLongLong(TDATA(&G, o)->fp); }
static PyObject *tensor_get_ndim(PyObject *o, void *c) { return PyLong_FromLong(TDATA(&G, o)->ndim); }

static int tensor_getbuffer(PyObject *o, Py_buffer *v, int flags) {
    TensorData *t = TDATA(&G, o);
    if ((flags & PyBUF_STRIDES) != PyBUF_STRIDES) {
        /* a consumer that cannot see strides may only get a C-contiguous block */
        Py_ssize_t s = 4;
        for (int i = t->ndim - 1; i >= 0; i--) {
            if (t->shape[i] > 1 && t->strides[i] != s) {
                PyErr_SetString(PyExc_BufferError, "non-contiguous tensor needs PyBUF_STRIDES");
                v->obj = NULL;
                return -1;
            }
            s *= t->shape[i];
        }
    }
    Py_ssize_t n = 1;
    Py_ssize_t last = 0;
    for (int i = 0; i < t->ndim; i++) { n *= t->shape[i]; last += (t->shape[i] - 1) * t->strides[i]; }
    if (n && t->offset + last + 4 > t->st->nbytes) { /* launch() results only carry a stub allocation */
        PyErr_SetString(PyExc_BufferError, "tensor storage is smaller than its logical view");
        v->obj = NULL;
        return -1;
    }
    v->buf = t->st->data + t->offset; v->len = n * 4; v->itemsize = 4; v->readonly = 0;
    v->ndim = t->ndim;
    v->format = (flags & PyBUF_FORMAT) ? "I" : NULL;
    v->shape = (flags & PyBUF_ND) == PyBUF_ND ? t->shape : NULL;
    v->strides = (flags & PyBUF_STRIDES) == PyBUF_STRIDES ? t->strides : NULL;
    v->suboffsets = NULL; v->internal = NULL;
    Py_INCREF(o); v->obj = o;
    return 0;
}

/* ---- DLPack-style capsule ---- */
#define CAP_NAME "pb_dltensor"
#define CAP_USED "used_pb_dltensor"
typedef struct Managed {
    Storage *st; int ndim; uint64_t fp;
    Py_ssize_t offset, shape[MAXDIM], strides[MAXDIM];
    void (*deleter)(struct Managed *);
} Managed;
static int64_t live_managed;
static void managed_del(Managed *m) {
    storage_unref(m->st); free(m);
    __atomic_sub_fetch(&live_managed, 1, __ATOMIC_RELAXED);
}
static void cap_destroy(PyObject *cap) {
    if (!PyCapsule_IsValid(cap, CAP_NAME)) return; /* consumed: consumer owns it */
    Managed *m = PyCapsule_GetPointer(cap, CAP_NAME);
    if (m) m->deleter(m);
}
static PyObject *tensor_dlpack(PyObject *o, PyObject *noarg) {
    TensorData *t = TDATA(&G, o);
    Managed *m = malloc(sizeof *m);
    if (!m) return PyErr_NoMemory();
    storage_ref(t->st);
    m->st = t->st; m->ndim = t->ndim; m->fp = t->fp; m->offset = t->offset; m->deleter = managed_del;
    memcpy(m->shape, t->shape, sizeof m->shape); memcpy(m->strides, t->strides, sizeof m->strides);
    __atomic_add_fetch(&live_managed, 1, __ATOMIC_RELAXED);
    PyObject *c = PyCapsule_New(m, CAP_NAME, cap_destroy);
    if (!c) managed_del(m);
    return c;
}
static PyObject *from_dlpack(PyObject *mod, PyObject *cap) {
    Managed *m = PyCapsule_GetPointer(cap, CAP_NAME); /* sets ValueError when already consumed */
    if (!m) return NULL;
    PyObject *o = alloc_obj(G.TensorType);
    if (!o) return NULL;
    TensorData *t = TDATA(&G, o);
    storage_ref(m->st);
    t->st = m->st; t->ndim = m->ndim; t->fp = mix(m->fp, 0xD1); t->offset = m->offset;
    memcpy(t->shape, m->shape, sizeof t->shape); memcpy(t->strides, m->strides, sizeof t->strides);
    if (PyCapsule_SetName(cap, CAP_USED) < 0) { Py_DECREF(o); return NULL; }
    m->deleter(m);
    return o;
}
static PyObject *live_capsules(PyObject *mod, PyObject *noarg) {
    return PyLong_FromLongLong(__atomic_load_n(&live_managed, __ATOMIC_RELAXED));
}

/* t.select(start, stop, step): zero-copy strided slice on dim 0 */
static PyObject *tensor_select(PyObject *o, PyObject *const *a, Py_ssize_t n) {
    if (n != 3) { PyErr_SetString(PyExc_TypeError, "select(start, stop, step)"); return NULL; }
    Py_ssize_t b = PyLong_AsSsize_t(a[0]), e = PyLong_AsSsize_t(a[1]), s = PyLong_AsSsize_t(a[2]);
    if (PyErr_Occurred()) return NULL;
    TensorData *t = TDATA(&G, o);
    if (t->ndim < 1 || s < 1 || b < 0 || e < b || e > t->shape[0]) { PyErr_SetString(PyExc_IndexError, "bad slice"); return NULL; }
    PyObject *r = alloc_obj(G.TensorType);
    if (!r) return NULL;
    TensorData *d = TDATA(&G, r);
    storage_ref(t->st);
    *d = *t;
    d->offset = t->offset + b * t->strides[0];
    d->shape[0] = (e - b + s - 1) / s; d->strides[0] = t->strides[0] * s;
    d->fp = mix(mix(mix(t->fp, (uint64_t)b), (uint64_t)e), (uint64_t)s);
    return r;
}

static PyMethodDef tensor_methods[] = {
    {"__pb_dlpack__", tensor_dlpack, METH_NOARGS, NULL},
    {"select", (PyCFunction)(void (*)(void))tensor_select, METH_FASTCALL, NULL},
    {NULL, NULL, 0, NULL}};
static PyGetSetDef tensor_getset[] = {
    {"shape", tensor_get_shape, NULL, NULL, NULL},
    {"fp", tensor_get_fp, NULL, NULL, NULL},
    {"ndim", tensor_get_ndim, NULL, NULL, NULL},
    {NULL, NULL, NULL, NULL, NULL}};
static PyType_Slot tensor_slots[] = {
    {Py_tp_new, tensor_new}, {Py_tp_dealloc, tensor_dealloc}, {Py_tp_methods, tensor_methods},
    {Py_tp_getset, tensor_getset}, {Py_bf_getbuffer, tensor_getbuffer}, {0, NULL}};
static PyType_Spec tensor_spec = {STR(PBNAME) ".Tensor", T_BASIC, 0, Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE, tensor_slots};

/* ---- Stream: the eager "launch" path ---- */
static PyObject *stream_new(PyTypeObject *type, PyObject *args, PyObject *kw) {
    allocfunc f = (allocfunc)PyType_GetSlot(type, Py_tp_alloc);
    return f(type, 0); /* tp_alloc zeroes the ring */
}
static int stream_traverse(PyObject *o, visitproc visit, void *arg) {
    StreamData *s = SDATA(&G, o);
    Py_VISIT(Py_TYPE(o));
    for (int i = 0; i < RING; i++) Py_VISIT(s->ring[i]);
    return 0;
}
static int stream_clear(PyObject *o) {
    StreamData *s = SDATA(&G, o);
    for (int i = 0; i < RING; i++) Py_CLEAR(s->ring[i]);
    return 0;
}
static void stream_dealloc(PyObject *o) {
    PyTypeObject *tp = Py_TYPE(o);
    PyObject_GC_UnTrack(o);
    stream_clear(o);
    freefunc f = (freefunc)PyType_GetSlot(tp, Py_tp_free);
    f(o);
    Py_DECREF(tp);
}
static void pin(PyObject *so, PyObject *t) {
    PyObject *old;
    Py_INCREF(t);
    Py_BEGIN_CRITICAL_SECTION(so);
    StreamData *s = SDATA(&G, so);
    int k = (int)(s->launched++ % RING);
    old = s->ring[k]; s->ring[k] = t;
    Py_END_CRITICAL_SECTION();
    Py_XDECREF(old);
}

static int kw_is(PyObject *name, const char *s) { return PyUnicode_CompareWithASCIIString(name, s) == 0; }

/* stream.launch(op:int, a:Tensor, b:Tensor|float|int, *, alpha=1.0, shape=None, inplace=False) */
static PyObject *stream_launch(PyObject *so, PyObject *const *a, Py_ssize_t nargs, PyObject *kwn) {
    if (nargs != 3) { PyErr_SetString(PyExc_TypeError, "launch(op, a, b, *, alpha, shape, inplace)"); return NULL; }
    double alpha = 1.0; PyObject *shp = NULL; int inplace = 0;
    Py_ssize_t nk = kwn ? PyTuple_Size(kwn) : 0;
    for (Py_ssize_t i = 0; i < nk; i++) {
        PyObject *k = PyTuple_GetItem(kwn, i), *v = a[nargs + i];
        if (kw_is(k, "alpha")) { alpha = PyFloat_AsDouble(v); if (alpha == -1.0 && PyErr_Occurred()) return NULL; }
        else if (kw_is(k, "shape")) shp = v == Py_None ? NULL : v;
        else if (kw_is(k, "inplace")) { inplace = PyObject_IsTrue(v); if (inplace < 0) return NULL; }
        else { PyErr_Format(PyExc_TypeError, "launch() got an unexpected keyword argument '%U'", k); return NULL; }
    }
    long op = PyLong_AsLong(a[0]);
    if (op == -1 && PyErr_Occurred()) return NULL;
    if (!IS_TENSOR(a[1])) { PyErr_SetString(PyExc_TypeError, "operand a must be a Tensor"); return NULL; }
    TensorData *ta = TDATA(&G, a[1]);
    uint64_t h = mix(ta->fp, (uint64_t)op), bits;
    if (IS_TENSOR(a[2])) {
        TensorData *tb = TDATA(&G, a[2]);
        h = mix(h, tb->fp);
        pin(so, a[2]);
    } else { /* python-scalar operand: the common x * 0.5 path */
        double d = PyFloat_AsDouble(a[2]);
        if (d == -1.0 && PyErr_Occurred()) return NULL;
        memcpy(&bits, &d, 8); h = mix(h, bits);
    }
    memcpy(&bits, &alpha, 8); h = mix(h, bits);
    Py_ssize_t shape[MAXDIM]; int nd = ta->ndim;
    if (shp) { nd = parse_shape(shp, shape); if (nd < 0) return NULL; }
    else memcpy(shape, ta->shape, sizeof shape);
    for (int i = 0; i < nd; i++) h = mix(h, (uint64_t)shape[i]);
    if (inplace) { ta->fp = h; pin(so, a[1]); Py_INCREF(a[1]); return a[1]; }
    Storage *st = storage_new(64);
    if (!st) return PyErr_NoMemory();
    PyObject *r = tensor_make(h, st, nd, shape);
    if (r) pin(so, r);
    return r;
}
static PyObject *stream_launched(PyObject *o, void *c) { return PyLong_FromUnsignedLongLong(SDATA(&G, o)->launched); }

static PyMethodDef stream_methods[] = {
    {"launch", (PyCFunction)(void (*)(void))stream_launch, METH_FASTCALL | METH_KEYWORDS, NULL},
    {NULL, NULL, 0, NULL}};
static PyGetSetDef stream_getset[] = {{"launched", stream_launched, NULL, NULL, NULL}, {NULL, NULL, NULL, NULL, NULL}};
static PyType_Slot stream_slots[] = {
    {Py_tp_new, stream_new}, {Py_tp_dealloc, stream_dealloc}, {Py_tp_traverse, stream_traverse},
    {Py_tp_clear, stream_clear}, {Py_tp_methods, stream_methods}, {Py_tp_getset, stream_getset}, {0, NULL}};
static PyType_Spec stream_spec = {STR(PBNAME) ".Stream", S_BASIC, 0, Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC, stream_slots};

/* ---- module functions ---- */
/* check_strided(obj) -> int: acquire a strided buffer, fold its metadata and
 * first/last items into a checksum, and release it. */
static PyObject *check_strided(PyObject *mod, PyObject *o) {
    Py_buffer v;
    if (PyObject_GetBuffer(o, &v, PyBUF_FULL_RO) < 0) return NULL;
    uint64_t h = mix((uint64_t)v.itemsize, (uint64_t)v.ndim);
    h = mix(h, (uint64_t)v.len);
    Py_ssize_t last = 0;
    for (int i = 0; i < v.ndim; i++) {
        h = mix(h, (uint64_t)v.shape[i]); h = mix(h, (uint64_t)v.strides[i]);
        last += (v.shape[i] - 1) * v.strides[i];
    }
    if (v.len) { h = mix(h, *(unsigned char *)v.buf); h = mix(h, *((unsigned char *)v.buf + last)); }
    if (v.format) for (const char *c = v.format; *c; c++) h = mix(h, (unsigned char)*c);
    PyBuffer_Release(&v);
    return PyLong_FromUnsignedLongLong(h);
}
/* call(f, x): native -> Python callback; exceptions must propagate intact */
static PyObject *call_back(PyObject *mod, PyObject *args) {
    PyObject *f, *x;
    if (!PyArg_ParseTuple(args, "OO", &f, &x)) return NULL;
    return PyObject_CallFunctionObjArgs(f, x, NULL);
}
static PyObject *abi_name(PyObject *mod, PyObject *noarg) {
#if defined(Py_TARGET_ABI3T)
    return PyUnicode_FromString("abi3t");
#elif defined(Py_LIMITED_API)
    return PyUnicode_FromString("abi3");
#else
    return PyUnicode_FromString("full");
#endif
}
static PyMethodDef mod_methods[] = {
    {"check_strided", check_strided, METH_O, NULL},
    {"from_dlpack", from_dlpack, METH_O, NULL},
    {"live_capsules", live_capsules, METH_NOARGS, NULL},
    {"call", call_back, METH_VARARGS, NULL},
    {"abi", abi_name, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL}};

static int mod_exec(PyObject *m) {
    if (!(G.TensorType = PyType_FromSpec(&tensor_spec))) return -1;
    if (!(G.StreamType = PyType_FromSpec(&stream_spec))) return -1;
    if (PyModule_AddObjectRef(m, "Tensor", G.TensorType) < 0) return -1;
    return PyModule_AddObjectRef(m, "Stream", G.StreamType);
}

#ifdef Py_TARGET_ABI3T
PyABIInfo_VAR(abi_info);
static PySlot mod_slots[] = {
    PySlot_STATIC_DATA(Py_mod_abi, &abi_info),
    PySlot_STATIC_DATA(Py_mod_name, STR(PBNAME)),
    PySlot_STATIC_DATA(Py_mod_methods, mod_methods),
    PySlot_FUNC(Py_mod_exec, mod_exec),
    PySlot_DATA(Py_mod_gil, Py_MOD_GIL_NOT_USED),
    PySlot_END};
PyMODEXPORT_FUNC CAT(PyModExport_, PBNAME)(void) { return mod_slots; }
#else
static PyModuleDef_Slot mod_slots[] = {
    {Py_mod_exec, mod_exec},
#ifdef Py_MOD_GIL_NOT_USED
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {0, NULL}};
static struct PyModuleDef mod_def = {PyModuleDef_HEAD_INIT, STR(PBNAME), NULL, 0, mod_methods, mod_slots, NULL, NULL, NULL};
PyMODINIT_FUNC CAT(PyInit_, PBNAME)(void) { return PyModuleDef_Init(&mod_def); }
#endif
