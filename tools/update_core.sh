#!/bin/sh
# Copies the C++ library ABSPACK into src/core/, from a clone of the repository abs-numerical-methods-core.
#
#   tools/update_core.sh <folder of the clone> [commit or tag, by default HEAD]
#
# The library is copied, and not a git submodule as in the Python package, because install_github() and the
# archives of GitHub leave submodules out.  Only what the compiled library needs is taken.
# Never change src/core/ by hand: change the library in its own repository, then run this script again.
set -eu
clone=${1:?"usage: tools/update_core.sh <clone of abs-numerical-methods-core> [commit or tag]"}
commit=$(git -C "$clone" rev-parse "${2:-HEAD}^{commit}")
target=$(cd "$(dirname "$0")/.." && pwd)/src/core

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
git -C "$clone" archive "$commit" cpp/include cpp/src | tar -x -C "$work"

# The headers really used, found by following the #include "..." lines from the sources.
cd "$work/cpp"
todo=$(ls src/*)
seen=""
while [ -n "$todo" ]; do
  next=""
  for file in $todo; do
    case " $seen " in *" $file "*) continue ;; esac
    seen="$seen $file"
    for name in $(sed -n 's/^ *# *include *"\([^"]*\)".*/\1/p' "$file"); do
      # As the compiler does: first the folder of the file, then include/.
      if [ -f "$(dirname "$file")/$name" ]; then next="$next $(dirname "$file")/$name"
      elif [ -f "include/$name" ]; then next="$next include/$name"
      else echo "$file includes $name, which was not found" >&2; exit 1
      fi
    done
  done
  todo=$next
done

rm -rf "$target"
mkdir -p "$target"
tar -c $seen | tar -x -C "$target"
echo "$commit" > "$target/COMMIT"
echo "src/core/ is now at commit $commit"
