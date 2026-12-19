Generated clips rejected from external validation (label does not match the class rule).
hf_manspread_p01.mp4  Higgsfield Seedance 2.5 (unlim), 2026-12-15. Prompt asked for wide-legged sitting with feet on the floor;
  output shows legs stretched sideways along the bench top (split-like, feet off the floor), person small in frame.
  MediaPipe itself was fine (100% detected, knee/ankle visibility 1.00, knee/shoulder 1.98) -> rejected for label validity, not for detection.
hf_leg_shake_p01.mp4  -> RESTORED to external/leg_shake/ after re-analysis (first check was wrong: the FFT was dominated by slow drift).
  With drift removed, the left knee oscillates at ~6 Hz with 36x the 2-8 Hz energy of a still clip (see results/external_leg_shake_check.png).
hf_leg_extend_p01.mp4  Higgsfield Seedance 2.5 (unlim), 2026-12-15. Prompt asked for front view, both legs straight out into the aisle.
  Output: near-side view (not frontal), man slumped forward dozing, only ONE leg stretched diagonally into the aisle, other leg bent.
  Mean knee angle 113 deg (straight leg would be ~160-180), far-side knee/ankle visibility 0.35 (self-occlusion from side view).
  Rejected: does not meet the leg_extend rule (both knees nearly straight) and the camera angle ignored the prompt.
  Could still be shown as a qualitative "realistic but ambiguous" example in failure analysis.
hf_cross_legged_p01.mp4  Higgsfield Seedance 2.5 (unlim), 2026-12-15. Prompt asked for both feet up on the seat (cross-legged).
  Output: good frontal view on a real-looking bench, but only one leg is folded up on the seat; a leg also goes straight
  down to a shoe on the floor and another shoe rests on the seat (anatomically inconsistent legs).
  MediaPipe tracked the floor shoe as the right ankle (visibility 0.90), knee/shoulder 1.44.
  Rejected: one-foot-up is excluded by the label rule, and the leg anatomy is broken.
hf_leg_extend_p02.mp4  -> RELABELED to manspread (moved to external/manspread/hf_manspread_p02b.mp4): knee/shoulder 1.63 meets the manspread rule (>=1.3).
hf_normal_p04.mp4  Higgsfield Seedance 2.5 (unlim), 2026-12-15. Prompt: woman in her 40s, long black padded coat, black slacks, frontal, normal sitting.
  Output: label is right (normal sitting) but the camera is far and diagonal, person small, and the knee-length black coat
  hides the legs: knee visibility 0.29/0.11, ankle 0.19/0.09 -> MediaPipe cannot see the legs.
  Rejected for detection quality. Realistic failure condition worth reporting: long dark winter coats (common on subways) hide the knees.
yt_manspread_01.mov  Screen recording of a TV news clip (SBS 8 News, subway manspreading report), 9.7 s.
  Rejected: knee-level close-up only; shoulders, heads and feet are outside the frame for the whole clip, and the
  target's legs overlap with neighbours. MediaPipe needs shoulders-to-feet (see crop test: waist-down knee vis 0.14-0.18).
yt_leg_extend_01.mov  Screen recording of a TV news clip (SBS 8 News, subway manners report), 0-7 s usable scene.
  Label is right (man in jeans with legs stretched far out, feet off the floor), shoulders-to-feet visible.
  Rejected for detection: full frame -> MediaPipe picks the woman on the right; cropping to the man -> 0/15 frames detected;
  masking the others -> detected but the skeleton collapses (knee vis 0.21/0.06, ankle 0.18/0.06, legs drawn inside the thigh).
  Likely causes: mosaic-blurred face (the detector relies on the face/upper body), crowded neighbours, unusual reclined pose.
  Lesson: broadcast footage with blurred faces is a poor source for MediaPipe.
  -> UPDATE: recovered as external/leg_extend/yt_leg_extend_01_facepatch.mp4 by pasting a face patch over the mosaic.
     Detection went from 0/15 (crop) to 113/113 frames; knee vis 0.85/0.47. Keep the face-patch note in the report.
yt_manspread_02.mov  Screen recording of SBS 8 News (row of 4 seated passengers, purple-vest man manspreading), scene 0-5 s.
  Label right, but the frame is cut at chest/neck: no heads, shoulders at the edge.
  Full frame: detected 14/15 but the skeleton merges two different people (left man's legs + woman's torso).
  Crop to the target: 0/15. Crop + pad above + pasted face: 15/15 but knee vis 0.08/0.30 (skeleton wrong). Rejected.
  -> UPDATE: recovered as external/manspread/yt_manspread_02_facepatch.mp4 (others blurred + headroom + face patch):
     46/46 detected, knee vis 0.76/0.89, knee/shoulder 2.14. The user confirmed the shoulders are in frame.

[update 12/15 18:00] Raw news recordings moved to data/external_raw/ (yt_leg_extend_01.mov, yt_manspread_02.mov, yt_normal_01.mov).
  All face patches were redone with scripts/face_patch.py, choosing a face whose head direction matches each person.
yt_leg_extend_02.mov (raw in data/external_raw/)  Same SBS scene as yt_normal_01, 2nd shot (frames 93-157). The user suggested the right man
  stretches his legs. Measured with face_patch (same face as yt_normal_01b): knee angle L 119 / R 116 deg, ankles 0.19 shoulder-widths
  in front of the hips, vs the same man in the 1st shot 114 / 99 deg, 0.00. Our AI leg_extend clips: 156/141 and 158/151 deg.
  -> only slightly forward, between normal and leg_extend. Not added (ambiguous label).
yt_manspread_03.mov (raw in data/external_raw/)  YouTube re-creation of NYC subway etiquette ads (people in full-body leotards), red person spreading.
  Rejected: shins and feet are below the frame (cut under the knee, not only the ankles); the leotard covers the face and the handheld camera
  zooms, so a fixed face patch cannot follow the head; the green person's hand lies on the red knee; a Finder window from the screen
  recording covers the heads in the middle frames. Full frame 12/15 detected but knee vis 0.47/0.38, ankle 0.29/0.11.
yt_leg_shake_03.mov (raw in data/external_raw/)  YouTube Shorts @VMCMEDICAL (leg shaking explainer; woman at a study desk, side view).
  Rejected: feet hidden behind the channel name/subscribe overlay, the table edge and chair cross the legs, and the side view
  hides the far leg. Detected 205/205 but knee vis 0.43/0.22, ankle 0.36/0.12, hips drawn outside the body. The high 2-8 Hz
  energy (ankles 4.4/3.6) is mostly tracking jitter, not a trustworthy shake signal.
yt_leg_shake_04.mov (raw in data/external_raw/)  Same @VMCMEDICAL Shorts, 2nd shot: man at a desk seen from behind/side against a bright window.
  Rejected: back view (no face), backlit so the legs are dark under the desk, chair legs cross his legs, channel overlay over the feet.
  Detected 170/170 but knee vis 0.26/0.03, ankle 0.44/0.05 -> legs not tracked.
yt_leg_shake_05.mov (raw in data/external_raw/)  Same @VMCMEDICAL Shorts, 3rd shot: woman at a desk, side view, 1.7 s before a cut to a skeleton graphic.
  Rejected without running MediaPipe: feet and shins below the frame / under the "Leg Shaking" caption and channel overlay,
  face hidden by her hand, side view hides the far leg, and only 1.7 s long.
yt_cross_legged_02.mov  @posture_fix_backssam Shorts: man sits normally on a stool, then cross-legged for only ~0.6 s before a cut -> too short. (Normal-sitting part had knee/shoulder 1.81 = not a clean normal either.)
yt_cross_legged_03.mov  KLAB video: knee/shin close-up, no head or shoulders -> unusable (same rule as leg close-ups). Finder window overlaps at the end.
yt_cross_legged_04.mov  KLAB video: side view, cross-legged on a chair, mask; knee vis 0.11/0.48, ankle 0.14/0.13, jitter >100% -> far leg hidden; then caption fades the frame grey and cuts.
yt_leg_shake_08.mov     Same BTS clip, 2nd shot: tracks the middle man, not the one the arrow marks; knee vis 0.47/0.68, ankle 0.30/0.53 -> rejected.
yt_leg_shake_06.mov  Subway prank-style video, 4 passengers, handheld camera. Each person analysed separately (blur others):
  hip-relative knee/foot jitter 0.8-3.3% shoulder width for ALL four, no one stands out (camera shake dominates) -> no clear shaker, rejected.
  (White-shirt man has crossed legs = normal variant; polo man knee/shoulder 1.29 = in the excluded 1.0-1.3 band.)
yt_leg_extend_03.mov FRONT part (frames 0-303) not used: exercise kicks, leg alternates extended (170) / bent (110-125) every ~1.7 s -> windows would mix normal and leg_extend. Side part kept as yt_leg_extend_03_side.mp4.
yt_leg_extend_04.mov  @Daily10Seconds "phone posture" Shorts: woman slouched with legs forward, side view. Knee angle only 128-140 (between our normal ~110 and leg_extend 150+),
  near leg hidden (knee vis drops 0.87 -> 0.10), then she sits normally. Borderline -> excluded at first,
  then RE-INCLUDED (first shot, frames 0-124) after the user's review: ankle reach 1.41 thigh lengths > all normal clips (0.63-1.15).
yt_leg_extend_05.mov  @term2946 subway Shorts, camera on the opposite seat: man's head and most of the torso above the frame,
  VS Code window covers frames ~450-640. Detected only 126/220, knee vis 0.63/0.59. Numbers say it is NOT leg_extend:
  ankle reach 1.02 thigh lengths (normal range 0.63-1.15; leg_extend 1.41-1.71), knee/shoulder 1.43 (manspread range), knee angle 123/104. Rejected.
