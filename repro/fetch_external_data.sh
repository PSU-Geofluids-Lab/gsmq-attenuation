#!/usr/bin/env bash
# Fetch the external datasets used by the papers into data/external/ and verify checksums. Run from v2/.
set -euo pipefail
D=data/external/nz_wide_2p3; mkdir -p "$D"
# uncompressed NZ-wide 2.3 velocity, Q_S and Q_P tables (Eberhart-Phillips, Bannister & Bourguignon 2024,
# doi:10.5281/zenodo.13799996, CC-BY 4.0; the same tables as records 6568301 and 5098356)
TABLES=https://zenodo.org/api/records/13799996/files
for f in Qpnzw2p3xyzltln.tbl.txt Qsnzw2p3xyzltln.tbl.txt vlnzw2p3dnxyzltln.tbl.txt; do
  [ -s "$D/$f" ] || curl -sSL -o "$D/$f" "$TABLES/$f/content"
done
# simul-format grids and READMEs of the Q model record (doi:10.5281/zenodo.5098356)
QREC=https://zenodo.org/api/records/5098356/files
for f in Qpnzw2p3.mod.txt Qsnzw2p3.mod.txt zenodo_README_Qnzwide2.3.txt zenodo_README_nzwide2.2.txt; do
  [ -s "$D/$f" ] || curl -sSL -o "$D/$f" "$QREC/$f/content"
done
(cd "$D" && sha256sum -c - <<'SUMS'
21f9d815cf480c187d1d730ec89b88df858eaf5df5a0ce679336e00ffa2b7715  Qpnzw2p3.mod.txt
358fb83b7d630ae847e80f4aad4e73cd36187aa9a9975478c14ce8df34f4560a  Qpnzw2p3xyzltln.tbl.txt
532713ac299f5e4989e9ec4f891e32d533607c6461d44bdee0d7ce562f8fdc2a  Qsnzw2p3.mod.txt
6d117ec4dd9c73771112ebc885488f8783efc908128200a3aa7444a9ba83939d  Qsnzw2p3xyzltln.tbl.txt
0681ac6425357ce9b232cd40da8ea8100e1e551e02b9a3284a1a4ff1392beefa  zenodo_README_nzwide2.2.txt
c1d128c42857399bb3970b24f2ad2f29ca4c3555e1aa8ee02679d7beb88b80da  zenodo_README_Qnzwide2.3.txt
52bc827d1897626a04a966036d76a11f73111cc7d930b83de9e25f55a3a427ee  vlnzw2p3dnxyzltln.tbl.txt
SUMS
)
