# pong-play.gif

**Pong, played by the model: one point won.** 11.3 seconds from one of the 24 long games in which the model took 50.9% of the points (exp316).

| | |
|---|---|
| Game | start 34000; the whole game ended 19 to 21 at frame 36,244 |
| Frames | 1,488 to 2,167 (680 frames, 340 decisions); the GIF repeats |
| Score at both ends | 1 to 0 before, 2 to 0 after (the model's points first; on the screen they stand on the right) |
| Who plays | the model is the green paddle on the right; the game's own opponent moves the left one |

**What happens.** The ball comes into play after about a second. The opponent returns it, the model returns it (about 4.0 s), the opponent returns it, the model returns it again (about 8.1 s), and the opponent misses (10.3 s, frame 2,108). The paddle trembles all the way: the buttons are 125 DOWN, 112 UP, 102 none, and one decision with no legal button, where nothing is pressed.

**Every button was chosen by the model** from the whole frame, one decision every 2 frames: UP, nothing or DOWN. The recording is a replay: Python pressed the logged buttons again. At all 18,122 decisions of the game the frame number and the true places of ball and paddle were those of the log, and so were all 40 points (`replay-checks.json`).

**What was done to the frames:** an upscale only. Each pixel of the emulator's 160 by 210 frame is shown as 3 by 3 pixels (nearest neighbour), in its exact colour. Nothing is drawn, cropped, painted or marked. Every second frame is shown, 30 a second, so the recording runs at the game's real speed (60 frames a second). The model was given the same frames whole, stretched to 512 by 512 with nearest pixels. The short black bar at the top left is the game's own.

**How it was chosen** (from the log, not by eye): the first point, in the order of the starts, that the model won after at least two returns of its own and in under 1,200 frames.
