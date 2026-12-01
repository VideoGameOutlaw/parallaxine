#!/bin/sh
# Builds the CLI, the tests and the benchmark without cmake. BUILD, CXX, CXXFLAGS and LDFLAGS can be overridden.
set -eu
cd "$(dirname "$0")"
B="${BUILD:-build}"
CXX="${CXX:-c++}"
FLAGS="-std=c++20 ${CXXFLAGS:--O2} -ffp-contract=off -Wall -Wextra -Wshadow -Isrc -Itests -Icli -pthread"
if [ "$(uname)" = Darwin ]; then LD="${LDFLAGS:--Wl,-adhoc_codesign}"; else LD="${LDFLAGS:-}"; fi
mkdir -p "$B"
objs() { # compile the given sources when older than any header or themselves; print object names
  for s in "$@"; do
    o="$B/$(echo "$s" | tr / _ | sed 's/\.cpp$/.o/')"
    echo "$o"
    if [ ! -f "$o" ] || [ -n "$(find "$s" src cli tests -name '*.hpp' -newer "$o" | head -1)" ] || [ "$s" -nt "$o" ]; then
      echo "$s" >> "$B/.todo"
    fi
  done
}
rm -f "$B/.todo"
LIB=$(objs src/*/*.cpp)
CLI=$(objs cli/*.cpp)
TST=$(objs tests/*.cpp)
BEN=$(objs tools/bench.cpp)
FUZ=$(objs tools/fuzz.cpp)
if [ -f "$B/.todo" ]; then
  xargs -P 4 -I{} sh -c 'o="'"$B"'/$(echo {} | tr / _ | sed "s/\.cpp$/.o/")"; '"$CXX $FLAGS"' -c {} -o "$o" || exit 255' < "$B/.todo"
fi
$CXX $FLAGS $LIB $TST -o "$B/parallaxine_tests" $LD
$CXX $FLAGS $LIB $CLI -o "$B/parallaxine" $LD
$CXX $FLAGS $LIB $BEN -o "$B/parallaxine_bench" $LD
$CXX $FLAGS $LIB $FUZ -o "$B/parallaxine_fuzz" $LD
