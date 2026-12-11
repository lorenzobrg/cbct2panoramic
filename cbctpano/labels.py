"""ToothFairy3 label ids (the 77 classes of cbctseg) grouped by the role they play in the panoramic geometry."""
import numpy as np

MANDIBLE, MAXILLA, CANAL, SINUS, PHARYNX, METAL, TOOTH_UP, TOOTH_LOW, SMALL_CANAL, PULP_UP, PULP_LOW, PULP = range(1, 13)

GROUP_NAMES = {
    MANDIBLE: "lower jawbone", MAXILLA: "upper jawbone", CANAL: "inferior alveolar canals", SINUS: "maxillary sinuses",
    PHARYNX: "pharynx", METAL: "bridges, crowns, implants", TOOTH_UP: "upper teeth", TOOTH_LOW: "lower teeth",
    SMALL_CANAL: "incisive and lingual canals", PULP_UP: "upper pulps", PULP_LOW: "lower pulps", PULP: "pulp",
}

GROUP_OF = np.zeros(256, np.uint8)  # label id -> group
GROUP_OF[1], GROUP_OF[2] = MANDIBLE, MAXILLA
GROUP_OF[[3, 4]] = CANAL
GROUP_OF[[5, 6]] = SINUS
GROUP_OF[7] = PHARYNX
GROUP_OF[[8, 9, 10]] = METAL
GROUP_OF[11:29] = TOOTH_UP
GROUP_OF[31:49] = TOOTH_LOW
GROUP_OF[[103, 104, 105]] = SMALL_CANAL
GROUP_OF[111:129] = PULP_UP
GROUP_OF[131:149] = PULP_LOW
GROUP_OF[50] = PULP  # cbctseg --pulp single
GROUP_OF[[19, 20, 29, 30, 39, 40, 119, 120, 129, 130, 139, 140]] = 0  # not FDI numbers

# Structures the panoramic must never miss: every voxel of these lies inside the sampled slab.
CRITICAL = (CANAL, METAL, TOOTH_UP, TOOTH_LOW, SMALL_CANAL, PULP_UP, PULP_LOW, PULP)
UPPER = (MAXILLA, SINUS, TOOTH_UP, PULP_UP)
LOWER = (MANDIBLE, CANAL, TOOTH_LOW, SMALL_CANAL, PULP_LOW)

# Side of the patient, for the labels that have one: +1 right, -1 left, 0 unknown.
SIDE_OF = np.zeros(256, np.int8)
SIDE_OF[[4, 6, 104]] = 1
SIDE_OF[[3, 5, 103]] = -1
for q, s in ((1, 1), (4, 1), (2, -1), (3, -1)):
    SIDE_OF[q * 10 + 1:q * 10 + 9] = s
    SIDE_OF[100 + q * 10 + 1:100 + q * 10 + 9] = s
