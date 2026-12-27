# pong-lock.gif

**Pong, the fault behind 88 of the 289 points the model lost: the paddle held at the top wall.** 8 seconds from the same game as `pong-play.gif` (exp316).

| | |
|---|---|
| Game | start 34000; the whole game ended 19 to 21 at frame 36,244 |
| Frames | 34,400 to 34,879 (480 frames, 240 decisions); the GIF repeats |
| Score at both ends | 18 to 9 before, 19 to 11 after (the model's points first; on the screen they stand on the right) |
| Who plays | the model is the green paddle on the right; the game's own opponent moves the left one |

**What happens.** The model wins a point (0.7 s, frame 34,443). Its green paddle then runs up into the top wall and from frame 34,456 (0.9 s) does not move again. Two points are lost past it (frames 34,703 and 34,843, at 5.1 and 7.4 s). In the game the paddle stayed there to its end: 894 decisions, no point for the model and 12 against, which turned 19 to 9 into 19 to 21.

**Why it stands still.** At the wall only 6 of the paddle's 16 rows of pixels show. The model looks for it and answers `none` (in 213 of the 240 decisions shown). For a thing that is not there the program asks for no button, so nothing moves, the next frame shows the same paddle, and the answer is `none` again. Over all 24 games there are 25 such stands at the top wall of 100 decisions or more; they hold 88 of the 289 points against the model and none for it, and each of the eight games that were played to 21 ends with 8 to 14 points against in a row, of which 7 to 13 fall in such stands. That the reading fails and the program then waits is in the log; why the half-hidden paddle is read as `none` is not known.

**Every button was chosen by the model** from the whole frame, one decision every 2 frames; here nearly all are "nothing" (222 of 240). The replay is the one of `pong-play.gif`: all 18,122 decisions and 40 points as in the log (`replay-checks.json`).

**What was done to the frames:** an upscale only. Each pixel of the emulator's 160 by 210 frame is shown as 3 by 3 pixels (nearest neighbour), in its exact colour. Nothing is drawn, cropped, painted or marked. Every second frame is shown, 30 a second, so the recording runs at the game's real speed (60 frames a second). The model was given the same frames whole, stretched to 512 by 512 with nearest pixels. The short black bar at the top left is the game's own.

**How it was chosen** (from the log): the first such stand in the order of the starts, with a second of play before it and two lost points.
