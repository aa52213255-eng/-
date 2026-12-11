"""Stock cross-section tables for the game's hand solver: rifle_sdf.json.
The stock is a loft of rounded-box sections (top, bottom, half width, squareness)
along the photo's x axis; the game rebuilds an approximate distance from them."""
import json, os, sys
import build_rifle as br
br.finish()
out = {"S": br.SCALE, "C": br.CENTRE.tolist(), "TOP": br.TOP, "BOT": br.BOT, "WID": br.WID, "POW": br.POW,
       "guard": [206, 253, 100, 121.5, 4.4]}
path = os.path.join(sys.argv[1], "rifle_sdf.json")
json.dump(out, open(path, "w"), separators=(",", ":")); print("ok", os.path.getsize(path), "bytes")
