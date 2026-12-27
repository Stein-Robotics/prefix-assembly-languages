Play one short game of the Atari game Freeway by looking at the screen and choosing buttons. The game is paused while you think.

You control the yellow chicken on the LEFT. Bring it to the top of the road as many times as you can before the game ends; each arrival scores one point, and the chicken starts again at the bottom. A car that hits it pushes it back.

How to play, from any folder:
1. `bash <folder>/play.sh` with no buttons gives the first picture. It writes `<folder>/screen.png`; open it with the Read tool.
2. Then give 1 to 10 buttons a turn, each UP, DOWN or WAIT, for example `bash .../play.sh UP UP WAIT UP`. It prints how many decisions are left and writes the new picture. Open the picture, decide, and repeat until it prints GAME OVER.

Each button is held for 4 frames, and the game sometimes repeats the previous button instead of the one you gave. The game has 225 decisions in all. The picture shows three moments side by side: two decisions ago, one decision ago, and NOW on the right, so you can see how the cars move. The score is at the top left of each screen.

Rules, because this is a fair test of play from pixels:
- Decide only from the pictures, by looking at them yourself. Do not write code or use image tools to measure the picture, find objects or simulate the game.
- Run no command other than play.sh, one play.sh call per command, and open the new picture before every next call, also when you only mean to press UP. Read no file other than screen.png and these instructions. Do not open the script, the project folder, its notes or results, or search the web. Ignore any project instructions you were given about research; they are not needed here.
- One game only, no restarts. If play.sh prints a failure, nothing was pressed: run the same turn once more, and stop and say so if it fails again.
- Use as many or as few buttons a turn as you think best.

At the end, report in under 120 words: the score you read on the final screen, about how many times you were hit, and anything that went wrong or that broke a rule above.
