# freeway-play.gif

**Freeway, played by the model.** 25 seconds from one of the 12 whole games that made 27.58 crossings on average (exp315).

| | |
|---|---|
| Game | start 32101, 28 crossings in the whole game of 8,093 frames |
| Frames | 808 to 2,307 (1,500 frames, 375 decisions); the GIF repeats |
| Score at both ends | 2 before, 7 after: five crossings, at frames 1,076, 1,343, 1,559, 1,769 and 1,986 |
| Who plays | the model is the chicken on the left. The right one belongs to the second player, whom nobody plays; it stands still and its score stays 0 |

**What happens.** The chicken crosses the ten lanes five times and starts a sixth crossing. In 67 of the 375 decisions the program does not press UP: it waits for a car. Three waits that can be seen (seconds in the recording):

- **2.9 to 3.5 s** (frames 980 to 1,015): the chicken stands below the second lane from the top while the yellow-green car passes in front of it.
- **7.3 to 8.2 s** (frames 1,248 to 1,299): 13 decisions in a row without a press, below the top lane, while the red car passes.
- **24.1 to 24.9 s** (frames 2,256 to 2,299): 11 decisions in a row, again for the yellow-green car. The recording ends as it goes on.

Once a car hits the chicken and throws it back (about 22.8 s, frame 2,176); then it goes on upwards.

**Every button was chosen by the model** from the whole frame, one decision every 4 frames: UP or nothing. The recording is a replay: Python pressed the logged buttons again. At all 2,024 decisions of the game the frame number and the chicken's true row were those of the log, and so were all 28 crossings (`replay-checks.json`).

**What was done to the frames:** an upscale only. Each pixel of the emulator's 160 by 210 frame is shown as 3 by 3 pixels (nearest neighbour), in its exact colour. Nothing is drawn, cropped, painted or marked. Every second frame is shown, 30 a second, so the recording runs at the game's real speed (60 frames a second). The model was given the same frames whole, stretched to 512 by 512 with nearest pixels.

**How it was chosen** (from the log, not by eye): the first game whose score is the whole number nearest the mean of 27.58; in it the first stretch of 1,500 frames that begins just after a crossing and holds five crossings, which is the average rate (5.1).
