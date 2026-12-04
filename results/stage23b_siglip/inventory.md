# Stage 23b inventory

- source: HF dataset CVML-TueAI/Breakfast-Actions (third-party copy), files in /data/breakfast_video/videos
- onecam set from Stage 23 list: 503 videos; used 492; excluded 11
- excluded: ['P18_cam01_P18_pancake excluded: diff=24 fps=15.0', 'P33_cam01_P33_juice excluded: diff=26 fps=15.0', 'P34_cam01_P34_coffee excluded: diff=136 fps=15.0', 'P34_cam01_P34_friedegg excluded: diff=646 fps=15.0', 'P34_cam01_P34_juice excluded: diff=73 fps=15.0', 'P34_cam01_P34_sandwich excluded: diff=38 fps=15.0', 'P34_cam01_P34_scrambledegg excluded: diff=167 fps=15.0', 'P35_cam01_P35_friedegg excluded: diff=20 fps=15.0', 'P35_cam01_P35_pancake excluded: diff=24 fps=15.0', 'P51_webcam01_P51_coffee excluded: diff=995 fps=15.0', 'P54_cam01_P54_pancake excluded: diff=928 fps=15.0']
- frame diff (video - groundTruth): {2: 463, 3: 7, 4: 5, 5: 5, 6: 1, 7: 2, 8: 1, 9: 2, 10: 2, 11: 1, 12: 1, 13: 2, 20: 1, 24: 2, 26: 1, 38: 1, 73: 1, 136: 1, 167: 1, 646: 1, 928: 1, 995: 1}
- fps values: {15.0: 503}; sizes: {'320x240': 498, '320x180': 5}
- people: 52; dishes: 10; cams: {'cam01': 423, 'webcam01': 57, 'stereo01': 4, 'webcam02': 7, 'cam02': 1}
- split1: train 372 vids/39 people, test 120 vids/13 people, overlap []
- split2: train 369 vids/39 people, test 123 vids/13 people, overlap []
- split3: train 371 vids/39 people, test 121 vids/13 people, overlap []
- split4: train 364 vids/39 people, test 128 vids/13 people, overlap []

## A* (Stage 23) re-checked on these videos (each kept dish >= 20 segs from >= 8 people)
- pour_milk: cereals 52seg/52p, coffee 33seg/33p, milk 56seg/51p, pancake 51seg/46p -> keep K=4 ['cereals', 'coffee', 'milk', 'pancake']
- crack_egg: friedegg 49seg/49p, pancake 46seg/46p, scrambledegg 48seg/48p -> keep K=3 ['friedegg', 'pancake', 'scrambledegg']
- take_plate: friedegg 28seg/27p, juice 10seg/10p, pancake 35seg/35p, salat 12seg/12p, sandwich 8seg/8p, scrambledegg 35seg/35p -> keep K=3 ['friedegg', 'pancake', 'scrambledegg']
- butter_pan: friedegg 19seg/19p, pancake 20seg/19p, scrambledegg 22seg/21p -> DROP
- take_cup: coffee 19seg/19p, milk 16seg/16p, tea 23seg/23p -> DROP
- pour_oil: friedegg 19seg/18p, pancake 13seg/12p, scrambledegg 18seg/18p -> DROP

- total frames (gt) 1055142, seconds ~70343; A* segments (>=1 s, kept dishes) 433

## Gate D0: excluded 11/503 (<=5%: True), |A*_23b|=3>=3 -> PASS
