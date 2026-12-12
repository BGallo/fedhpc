#pragma once
// Scope dispatch for options.def entries: FEDMIP_IF_<what>_<scope>(code)
// keeps code for the scopes it names.
#define FEDMIP_IF_BOTH_BOTH(...) __VA_ARGS__
#define FEDMIP_IF_BOTH_SOLVER(...)
#define FEDMIP_IF_BOTH_INTERNAL(...)
#define FEDMIP_IF_PUBLIC_BOTH(...) __VA_ARGS__
#define FEDMIP_IF_PUBLIC_SOLVER(...) __VA_ARGS__
#define FEDMIP_IF_PUBLIC_INTERNAL(...)
