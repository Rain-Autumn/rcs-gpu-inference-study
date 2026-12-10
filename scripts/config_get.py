#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Print values of a study config for the shell scripts: config_get.py CONFIG key.path [...]"""

import sys
import tomllib

if len(sys.argv) < 3:
    sys.exit("usage: config_get.py CONFIG key.path [key.path ...]")
with open(sys.argv[1], "rb") as f:
    c = tomllib.load(f)
for path in sys.argv[2:]:
    v = c
    for k in path.split("."):
        v = v[k]
    print(v)
