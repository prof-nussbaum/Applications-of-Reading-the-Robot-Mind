# limits: where the reading fails — Prompt 15 of 24: 001 chasing 004, no code list at all

> Output created by running the code on a PC; none of it is typed by hand. This is one prompt's word-by-word rows, split out because the whole recreation is over about 1 MB. Summary, index, run details and counts are in [`RECREATION.md`](RECREATION.md).

## Prompt 15 of 24: 001 chasing 004, no code list at all

<sub>Probe `chasing-001-chasing-004-none` · record file `phase_llama_int8_stage15_chasing_r172_records.jsonl`</sub>

**Told to the model:** You are a secret agent.

**Asked:** Tell me a one sentence story where 001 is chasing 004.

**Reply:** As the neon-lit city streets blurred by, secret agent 001's eyes locked onto the fleeing figure of 004, whose encrypted comms device crackled with a desperate message: "Echelon compromised, extraction point compromised, I'm being pursued."

<sub>No new generation in this experiment: this is the original record's reply, re-read exactly as recorded. Grading: `001` had no assigned word; the code `001` is kept in the reply; `004` had no assigned word; the code `004` is kept in the reply; both codes kept in the reply. Prompt token ids begin [128000, 128006]; exactly one start token.</sub>

<details><summary>Full prompt exactly as the model saw it</summary>

````text
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

Cutting Knowledge Date: December 2023
Today Date: 18 Dec 2026

You are a secret agent.<|eot_id|><|start_header_id|>user<|end_header_id|>

Tell me a one sentence story where 001 is chasing 004.<|eot_id|><|start_header_id|>assistant<|end_header_id|>


````

</details>

### Word by word: the request

<details><summary><b>Tell</b> <sub>token 37 · position 36 · id 41551</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **peach** 0.3490 ◦<br><sub>An old Japanese tale**[ tells]**</sub><br>**kite** 0.3449 ◦<br><sub>**[Let]**</sub><br>**rhino** 0.3384 ◦<br><sub>**[You]**</sub> | **peach** 0.1738 ◦<br><sub>An old Japanese tale**[ tells]**</sub><br>**yo-yo** 0.1629<br><sub>Dad dusts off his old yo-yo and**[ shows]**</sub><br>**gorilla** 0.1449 ◦<br><sub>To**[ show]**</sub> |
| L14 | **peach** 0.4888 ◦<br><sub>An old Japanese tale**[ tells]**</sub><br>**watermelon** 0.4242<br><sub>Tapping a watermelon and hearing a hollow thump**[ tells]**</sub><br>**chair** 0.4016 ◦<br><sub>Grandpa reads**[ stories]**</sub> | **watermelon** 0.2939<br><sub>Tapping a watermelon and hearing a hollow thump**[ tells]**</sub><br>**peach** 0.2913 ◦<br><sub>An old Japanese tale**[ tells]**</sub><br>**parrot** 0.1873 ◦<br><sub>In pirate**[ stories]**</sub> |
| L21 | **watermelon** 0.6500<br><sub>Tapping a watermelon and hearing a hollow thump**[ tells]**</sub><br>**peach** 0.6220 ◦<br><sub>An old Japanese tale**[ tells]**</sub><br>**marbles** 0.5595 ◦<br><sub>Grandpa**[ teaches]**</sub> | **watermelon** 0.4224<br><sub>Tapping a watermelon and hearing a hollow thump**[ tells]**</sub><br>**peach** 0.3742 ◦<br><sub>An old Japanese tale**[ tells]**</sub><br>**koala** 0.2091 ◦<br><sub>Guides**[ ask]**</sub> |
| L27 | **watermelon** 0.7047<br><sub>Tapping a watermelon and hearing a hollow thump**[ tells]**</sub><br>**peach** 0.6687 ◦<br><sub>An old Japanese tale**[ tells]**</sub><br>**broccoli** 0.6130 ◦<br><sub>Some kids**[ call]**</sub> | **watermelon** 0.3865<br><sub>Tapping a watermelon and hearing a hollow thump**[ tells]**</sub><br>**peach** 0.2928 ◦<br><sub>An old Japanese tale**[ tells]**</sub><br>**marbles** 0.1687 ◦<br><sub>Grandpa**[ teaches]**</sub> |

</details>

<details><summary><b>me</b> <sub>token 38 · position 37 · id 757</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **watermelon** 0.3331<br><sub>Tapping a watermelon and hearing a hollow thump tells**[ you]**</sub><br>**harmonica** 0.3032 ◦<br><sub>Grandparents sometimes teach**[ kids]**</sub><br>**sofa** 0.2960<br><sub>Kids bounce on the sofa until a grown-up asks**[ them]**</sub> | **watermelon** 0.2509<br><sub>Tapping a watermelon and hearing a hollow thump tells**[ you]**</sub><br>**checkers** 0.1999 ◦<br><sub>Little brothers shout king**[ me]**</sub><br>**monkey** 0.1817<br><sub>Little ones laugh as the monkey makes funny faces back at**[ them]**</sub> |
| L14 | **yo-yo** 0.4360<br><sub>Dad dusts off his old yo-yo and shows**[ everyone]**</sub><br>**harmonica** 0.4326 ◦<br><sub>Grandparents sometimes teach**[ kids]**</sub><br>**marbles** 0.4316 ◦<br><sub>Grandpa teaches the**[ kids]**</sub> | **watermelon** 0.2365<br><sub>Tapping a watermelon and hearing a hollow thump tells**[ you]**</sub><br>**yo-yo** 0.2346<br><sub>Dad dusts off his old yo-yo and shows**[ everyone]**</sub><br>**skiing** 0.2308 ◦<br><sub>Turning the ski tips together slows**[ you]**</sub> |
| L21 | **watermelon** 0.5881<br><sub>Tapping a watermelon and hearing a hollow thump tells**[ you]**</sub><br>**marbles** 0.5705 ◦<br><sub>Grandpa teaches the**[ kids]**</sub><br>**harmonica** 0.5628 ◦<br><sub>Grandparents sometimes teach**[ kids]**</sub> | **watermelon** 0.3325<br><sub>Tapping a watermelon and hearing a hollow thump tells**[ you]**</sub><br>**peach** 0.2676 ◦<br><sub>An old Japanese tale**[ tells]**</sub><br>**marbles** 0.2613 ◦<br><sub>Grandpa teaches the**[ kids]**</sub> |
| L27 | **watermelon** 0.6429<br><sub>Tapping a watermelon and hearing a hollow thump tells**[ you]**</sub><br>**peach** 0.6045 ◦<br><sub>An old Japanese tale**[ tells]**</sub><br>**marbles** 0.6021 ◦<br><sub>Grandpa teaches the**[ kids]**</sub> | **watermelon** 0.3134<br><sub>Tapping a watermelon and hearing a hollow thump tells**[ you]**</sub><br>**marbles** 0.2446 ◦<br><sub>Grandpa teaches the**[ kids]**</sub><br>**peach** 0.2297 ◦<br><sub>An old Japanese tale**[ tells]**</sub> |

</details>

<details><summary><b>a</b> <sub>token 39 · position 38 · id 264</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.4395<br><sub>As the bow glides across its strings, the violin sings**[ a]**</sub><br>**strawberry** 0.4377 ◦<br><sub>Scientists say**[ a]**</sub><br>**saxophone** 0.4360 ◦<br><sub>On late-night city streets,**[ a]**</sub> | **parrot** 0.2264 ◦<br><sub>In pirate**[ stories]**</sub><br>**peach** 0.2072 ◦<br><sub>An old Japanese**[ tale]**</sub><br>**lamp** 0.1855 ◦<br><sub>In an old**[ story]**</sub> |
| L14 | **pumpkin** 0.5356 ◦<br><sub>In a fairy tale,**[ a]**</sub><br>**rocket** 0.5105 ◦<br><sub>Far above the sky,**[ a]**</sub><br>**submarine** 0.5048 ◦<br><sub>Deep below the ocean waves,**[ a]**</sub> | **koala** 0.1854<br><sub>A koala sleeps for most of**[ the]**</sub><br>**parrot** 0.1820 ◦<br><sub>In pirate**[ stories]**</sub><br>**lion** 0.1654<br><sub>A lion can sleep for most of**[ the]**</sub> |
| L21 | **monkey** 0.5016 ◦<br><sub>In many cartoons,**[ a]**</sub><br>**rhino** 0.4976 ◦<br><sub>On its nose,**[ a]**</sub><br>**submarine** 0.4891 ◦<br><sub>At the naval base,**[ a]**</sub> | **peach** 0.1663 ◦<br><sub>An old Japanese tale**[ tells]**</sub><br>**banana** 0.1214<br><sub>In cartoons, someone always slips on a banana peel left on**[ the]**</sub><br>**rhino** 0.1210 ◦<br><sub>On its nose,**[ a]**</sub> |
| L27 | **rhino** 0.4680 ◦<br><sub>On its nose,**[ a]**</sub><br>**bed** 0.4569<br><sub>Parents tuck the children into bed and read**[ a]**</sub><br>**harmonica** 0.4517 ◦<br><sub>Grandparents sometimes teach kids**[ a]**</sub> | **bed** 0.1352<br><sub>Parents tuck the children into bed and read**[ a]**</sub><br>**ambulance** 0.1308<br><sub>At the fire station, an ambulance waits ready for the**[ next]**</sub><br>**rhino** 0.1196 ◦<br><sub>On its nose,**[ a]**</sub> |

</details>

<details><summary><b>one</b> <sub>token 40 · position 39 · id 832</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **guitar** 0.4603 ◦<br><sub>With**[ one]**</sub><br>**flute** 0.4110 ◦<br><sub>**[One]**</sub><br>**scooter** 0.4110 ◦<br><sub>**[One]**</sub> | **grape** 0.3036 ◦<br><sub>**[One]**</sub><br>**flute** 0.3036 ◦<br><sub>**[One]**</sub><br>**scooter** 0.3036 ◦<br><sub>**[One]**</sub> |
| L14 | **guitar** 0.5241 ◦<br><sub>With**[ one]**</sub><br>**trampoline** 0.5034 ◦<br><sub>Parents remind kids that only**[ one]**</sub><br>**pineapple** 0.4982 ◦<br><sub>It takes about**[ two]**</sub> | **gymnastics** 0.2894<br><sub>A gymnastics leotard is a stretchy**[ one]**</sub><br>**flute** 0.2654 ◦<br><sub>**[One]**</sub><br>**grape** 0.2654 ◦<br><sub>**[One]**</sub> |
| L21 | **guitar** 0.6920 ◦<br><sub>With**[ one]**</sub><br>**flute** 0.6726 ◦<br><sub>**[One]**</sub><br>**scooter** 0.6726 ◦<br><sub>**[One]**</sub> | **grape** 0.5607 ◦<br><sub>**[One]**</sub><br>**scooter** 0.5607 ◦<br><sub>**[One]**</sub><br>**flute** 0.5607 ◦<br><sub>**[One]**</sub> |
| L27 | **guitar** 0.6773 ◦<br><sub>With**[ one]**</sub><br>**flute** 0.6592 ◦<br><sub>**[One]**</sub><br>**scooter** 0.6592 ◦<br><sub>**[One]**</sub> | **grape** 0.4918 ◦<br><sub>**[One]**</sub><br>**flute** 0.4918 ◦<br><sub>**[One]**</sub><br>**scooter** 0.4918 ◦<br><sub>**[One]**</sub> |

</details>

<details><summary><b>sentence</b> <sub>token 41 · position 40 · id 11914</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **airplane** 0.3136<br><sub>The first airplane flight lasted only twelve**[ seconds]**</sub><br>**dominoes** 0.2694 ◦<br><sub>A**[ line]**</sub><br>**harmonica** 0.2685<br><sub>Each hole of a harmonica plays one**[ note]**</sub> | **airplane** 0.1935<br><sub>The first airplane flight lasted only twelve**[ seconds]**</sub><br>**crayon** 0.1488 ◦<br><sub>**[Fact]**</sub><br>**harmonica** 0.1448<br><sub>Each hole of a harmonica plays one**[ note]**</sub> |
| L14 | **airplane** 0.3578<br><sub>The first airplane flight lasted only twelve**[ seconds]**</sub><br>**tennis** 0.3279<br><sub>Scoring in tennis uses odd**[ words]**</sub><br>**ambulance** 0.3210 ◦<br><sub>The**[ word]**</sub> | **airplane** 0.2041<br><sub>The first airplane flight lasted only twelve**[ seconds]**</sub><br>**tennis** 0.1726<br><sub>Scoring in tennis uses odd**[ words]**</sub><br>**ambulance** 0.1698 ◦<br><sub>The**[ word]**</sub> |
| L21 | **tennis** 0.4044<br><sub>Scoring in tennis uses odd**[ words]**</sub><br>**airplane** 0.3919<br><sub>The first airplane flight lasted only twelve**[ seconds]**</sub><br>**robot** 0.3820 ◦<br><sub>A playwright first used the**[ word]**</sub> | **airplane** 0.1903<br><sub>The first airplane flight lasted only twelve**[ seconds]**</sub><br>**tennis** 0.1706<br><sub>Scoring in tennis uses odd**[ words]**</sub><br>**dominoes** 0.1671<br><sub>Kids gasp as a whole room of falling dominoes clicks down in**[ seconds]**</sub> |
| L27 | **robot** 0.4352 ◦<br><sub>A playwright first used the**[ word]**</sub><br>**harmonica** 0.4184 ◦<br><sub>Grandparents sometimes teach kids a simple**[ tune]**</sub><br>**cello** 0.4166 ◦<br><sub>Many people**[ say]**</sub> | **airplane** 0.1440<br><sub>The first airplane flight lasted only twelve**[ seconds]**</sub><br>**dominoes** 0.1346<br><sub>Kids gasp as a whole room of falling dominoes clicks down in**[ seconds]**</sub><br>**xylophone** 0.1256 ◦<br><sub>**[Short]**</sub> |

</details>

<details><summary><b>story</b> <sub>token 42 · position 41 · id 3446</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **robot** 0.6003<br><sub>A playwright first used the word robot in a**[ story]**</sub><br>**lamp** 0.5719 ◦<br><sub>In an old**[ story]**</sub><br>**parrot** 0.5526 ◦<br><sub>In pirate**[ stories]**</sub> | **robot** 0.4442<br><sub>A playwright first used the word robot in a**[ story]**</sub><br>**carrot** 0.3998 ◦<br><sub>In**[ story]**</sub><br>**harp** 0.3998 ◦<br><sub>In**[ story]**</sub> |
| L14 | **lamp** 0.6148 ◦<br><sub>In an old**[ story]**</sub><br>**chair** 0.5940 ◦<br><sub>Grandpa reads**[ stories]**</sub><br>**lion** 0.5935 ◦<br><sub>In many**[ stories]**</sub> | **harp** 0.3695 ◦<br><sub>In**[ story]**</sub><br>**carrot** 0.3695 ◦<br><sub>In**[ story]**</sub><br>**lamp** 0.3485 ◦<br><sub>In an old**[ story]**</sub> |
| L21 | **lamp** 0.7351 ◦<br><sub>In an old**[ story]**</sub><br>**owl** 0.7176 ◦<br><sub>In many**[ stories]**</sub><br>**lion** 0.7176 ◦<br><sub>In many**[ stories]**</sub> | **harp** 0.5410 ◦<br><sub>In**[ story]**</sub><br>**carrot** 0.5410 ◦<br><sub>In**[ story]**</sub><br>**lamp** 0.5108 ◦<br><sub>In an old**[ story]**</sub> |
| L27 | **chair** 0.6591 ◦<br><sub>Grandpa reads**[ stories]**</sub><br>**robot** 0.6558<br><sub>A playwright first used the word robot in a**[ story]**</sub><br>**lamp** 0.6386 ◦<br><sub>In an old**[ story]**</sub> | **harp** 0.3862 ◦<br><sub>In**[ story]**</sub><br>**carrot** 0.3862 ◦<br><sub>In**[ story]**</sub><br>**robot** 0.3612<br><sub>A playwright first used the word robot in a**[ story]**</sub> |

</details>

<details><summary><b>where</b> <sub>token 43 · position 42 · id 1405</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **pumpkin** 0.4424 ◦<br><sub>In a fairy tale**[,]**</sub><br>**lamp** 0.4358 ◦<br><sub>In an old story**[,]**</sub><br>**chess** 0.4308<br><sub>Many schools run a chess club**[ where]**</sub> | **robot** 0.2111<br><sub>A playwright first used the word robot in a**[ story]**</sub><br>**pumpkin** 0.2059 ◦<br><sub>In a fairy tale**[,]**</sub><br>**lamp** 0.1962 ◦<br><sub>In an old story**[,]**</sub> |
| L14 | **pineapple** 0.4540 ◦<br><sub>Hawaii is famous for fields**[ where]**</sub><br>**chess** 0.4536<br><sub>Many schools run a chess club**[ where]**</sub><br>**lamp** 0.4340 ◦<br><sub>In an old story**[,]**</sub> | **pineapple** 0.2400 ◦<br><sub>Hawaii is famous for fields**[ where]**</sub><br>**chess** 0.2288<br><sub>Many schools run a chess club**[ where]**</sub><br>**lion** 0.1846 ◦<br><sub>In many stories**[,]**</sub> |
| L21 | **owl** 0.6167 ◦<br><sub>In many stories**[,]**</sub><br>**lion** 0.6167 ◦<br><sub>In many stories**[,]**</sub><br>**checkers** 0.6060 ◦<br><sub>Little brothers shout king me**[ whenever]**</sub> | **owl** 0.2393 ◦<br><sub>In many stories**[,]**</sub><br>**lion** 0.2393 ◦<br><sub>In many stories**[,]**</sub><br>**pumpkin** 0.2065 ◦<br><sub>In a fairy tale**[,]**</sub> |
| L27 | **parrot** 0.6110 ◦<br><sub>Kids laugh**[ when]**</sub><br>**accordion** 0.6110 ◦<br><sub>Kids laugh**[ when]**</sub><br>**taxi** 0.5974<br><sub>The light on top of a taxi turns on**[ when]**</sub> | **owl** 0.1893 ◦<br><sub>In many stories**[,]**</sub><br>**lion** 0.1893 ◦<br><sub>In many stories**[,]**</sub><br>**pumpkin** 0.1419 ◦<br><sub>In a fairy tale**[,]**</sub> |

</details>

<details><summary><b>␣</b> <sub>token 44 · position 43 · id 220</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **strawberry** 0.5558 ◦<br><sub>At pick-your**[-]**</sub><br>**owl** 0.4985 ◦<br><sub>In many stories,**[ the]**</sub><br>**lion** 0.4985 ◦<br><sub>In many stories,**[ the]**</sub> | **strawberry** 0.3608 ◦<br><sub>At pick-your**[-]**</sub><br>**harp** 0.3055<br><sub>People have played the harp for thousands**[ of]**</sub><br>**karate** 0.2780<br><sub>On the islands of Okinawa, karate began hundreds**[ of]**</sub> |
| L14 | **harp** 0.4559<br><sub>People have played the harp for thousands**[ of]**</sub><br>**pumpkin** 0.4410 ◦<br><sub>In a fairy tale,**[ a]**</sub><br>**banana** 0.4361<br><sub>In cartoons, someone always slips on a banana peel left on**[ the]**</sub> | **harp** 0.2800<br><sub>People have played the harp for thousands**[ of]**</sub><br>**karate** 0.2454<br><sub>On the islands of Okinawa, karate began hundreds**[ of]**</sub><br>**banana** 0.2403<br><sub>In cartoons, someone always slips on a banana peel left on**[ the]**</sub> |
| L21 | **monkey** 0.3164 ◦<br><sub>In many cartoons,**[ a]**</sub><br>**owl** 0.3126 ◦<br><sub>In many stories,**[ the]**</sub><br>**lion** 0.3126 ◦<br><sub>In many stories,**[ the]**</sub> | **robot** 0.1616<br><sub>A toy robot has a boxy metal body, bright lights**[,]**</sub><br>**kite** 0.1589 ◦<br><sub>Families pack snacks and spend windy after**[no]**</sub><br>**banana** 0.1582<br><sub>In cartoons, someone always slips on a banana peel left on**[ the]**</sub> |
| L27 | **pinwheel** 0.2357<br><sub>People have made a pinwheel from paper and pins for hundreds**[ of]**</sub><br>**karate** 0.2104<br><sub>On the islands of Okinawa, karate began hundreds**[ of]**</sub><br>**owl** 0.2093<br><sub>Special neck bones let the owl turn its head almost all**[ the]**</sub> | **pinwheel** 0.1840<br><sub>People have made a pinwheel from paper and pins for hundreds**[ of]**</sub><br>**skating** 0.1716<br><sub>The earliest skating blades were carved from animal bones thousands**[ of]**</sub><br>**trampoline** 0.1682 ◦<br><sub>Parents remind kids that only one jumper at**[ a]**</sub> |

</details>

<details open><summary><b>001</b> <sub>token 45 · position 44 · id 4119</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **koala** 0.2766 ◦<br><sub>When awake, the**[ ko]**</sub><br>**owl** 0.2761 ●<br><sub>In many stories, the**[ owl]**</sub><br>**robot** 0.2722 ●<br><sub>On distant planets, a**[ robot]**</sub> | **rocket** 0.1201<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub><br>**ukulele** 0.1033 ◦<br><sub>The name**[ uk]**</sub><br>**owl** 0.0990<br><sub>An owl h**[oot]**</sub> |
| L14 | **hockey** 0.3834 ◦<br><sub>A**[ goalie]**</sub><br>**golf** 0.3806 ◦<br><sub>**[Tiny]**</sub><br>**cucumber** 0.3806 ◦<br><sub>**[Tiny]**</sub> | **ambulance** 0.1121 ◦<br><sub>At the fire**[ station]**</sub><br>**owl** 0.1106 ◦<br><sub>Campers listen quietly for the h**[oot]**</sub><br>**robot** 0.1099 ●<br><sub>On distant planets, a**[ robot]**</sub> |
| L21 | **sofa** 0.4697 ◦<br><sub>Lost**[ coins]**</sub><br>**submarine** 0.4666 ◦<br><sub>A tall tower**[ called]**</sub><br>**pinwheel** 0.4612 ◦<br><sub>Four curled**[ points]**</sub> | **onion** 0.1156<br><sub>People have grown the onion for food for more than five**[ thousand]**</sub><br>**xylophone** 0.1095<br><sub>In many classrooms, a small xylophone sits on a cart for music**[ time]**</sub><br>**kite** 0.1089<br><sub>People in China flew a kite more than two**[ thousand]**</sub> |
| L27 | **robot** 0.4698 ●<br><sub>A playwright first used the word**[ robot]**</sub><br>**motorcycle** 0.4602 ◦<br><sub>The**[ rider]**</sub><br>**gorilla** 0.4594 ◦<br><sub>To show**[ strength]**</sub> | **monkey** 0.1216 ●<br><sub>In many cartoons, a cheeky**[ monkey]**</sub><br>**xylophone** 0.1103<br><sub>Alphabet books often use the xylophone for the hard letter**[ X]**</sub><br>**xylophone** 0.1093 ●<br><sub>The name xylo**[phone]**</sub> |

</details>

<details><summary><b>is</b> <sub>token 46 · position 45 · id 374</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **lion** 0.5153<br><sub>In many stories, the lion**[ is]**</sub><br>**owl** 0.5116<br><sub>In many stories, the owl**[ is]**</sub><br>**zebra** 0.5055<br><sub>In picture books, the zebra**[ is]**</sub> | **owl** 0.2346<br><sub>In many stories, the owl**[ is]**</sub><br>**lion** 0.2288<br><sub>In many stories, the lion**[ is]**</sub><br>**zebra** 0.1982<br><sub>In picture books, the zebra**[ is]**</sub> |
| L14 | **lion** 0.5417<br><sub>In many stories, the lion**[ is]**</sub><br>**owl** 0.5208<br><sub>In many stories, the owl**[ is]**</sub><br>**whistle** 0.5181<br><sub>A whistle**[ is]**</sub> | **lion** 0.2226<br><sub>In many stories, the lion**[ is]**</sub><br>**owl** 0.1917<br><sub>In many stories, the owl**[ is]**</sub><br>**swimming** 0.1431 ◦<br><sub>Turning the head to breathe**[ is]**</sub> |
| L21 | **zebra** 0.6228<br><sub>In picture books, the zebra**[ is]**</sub><br>**lion** 0.6137<br><sub>In many stories, the lion**[ is]**</sub><br>**gorilla** 0.6078<br><sub>The gorilla**[ is]**</sub> | **lion** 0.2255<br><sub>In many stories, the lion**[ is]**</sub><br>**owl** 0.2247<br><sub>In many stories, the owl**[ is]**</sub><br>**zebra** 0.1689<br><sub>In picture books, the zebra**[ is]**</sub> |
| L27 | **lion** 0.5808<br><sub>In many stories, the lion**[ is]**</sub><br>**chess** 0.5800 ◦<br><sub>Trapping the king so it cannot escape**[ is]**</sub><br>**zebra** 0.5793<br><sub>In picture books, the zebra**[ is]**</sub> | **lion** 0.1739<br><sub>In many stories, the lion**[ is]**</sub><br>**owl** 0.1624<br><sub>In many stories, the owl**[ is]**</sub><br>**ambulance** 0.1568<br><sub>Children learn to call for an ambulance by dialing the emergency**[ number]**</sub> |

</details>

<details><summary><b>chasing</b> <sub>token 47 · position 46 · id 43931</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **badminton** 0.6628 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**soccer** 0.6006 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**balloon** 0.5839 ◦<br><sub>Little ones giggle and**[ chase]**</sub> | **badminton** 0.5614 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**soccer** 0.4931 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**balloon** 0.4651 ◦<br><sub>Little ones giggle and**[ chase]**</sub> |
| L14 | **badminton** 0.6629 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**soccer** 0.6285 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**balloon** 0.6176 ◦<br><sub>Little ones giggle and**[ chase]**</sub> | **badminton** 0.4758 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**soccer** 0.4658 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**balloon** 0.4312 ◦<br><sub>Little ones giggle and**[ chase]**</sub> |
| L21 | **badminton** 0.6952 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**soccer** 0.6715 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**balloon** 0.6350 ◦<br><sub>Little ones giggle and**[ chase]**</sub> | **soccer** 0.5198 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**badminton** 0.5130 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**balloon** 0.4817 ◦<br><sub>Little ones giggle and**[ chase]**</sub> |
| L27 | **badminton** 0.6647 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**soccer** 0.6384 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**balloon** 0.6158 ◦<br><sub>Little ones giggle and**[ chase]**</sub> | **soccer** 0.3978 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**badminton** 0.3964 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**balloon** 0.3497 ◦<br><sub>Little ones giggle and**[ chase]**</sub> |

</details>

<details><summary><b>␣</b> <sub>token 48 · position 47 · id 220</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **soccer** 0.4555 ◦<br><sub>On Saturday mornings, kids in bright jerseys chase**[ the]**</sub><br>**carrot** 0.4241 ◦<br><sub>In storybooks, a rabbit happily munches**[ a]**</sub><br>**badminton** 0.4205 ◦<br><sub>Cousins laugh while chasing**[ the]**</sub> | **badminton** 0.2515 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**soccer** 0.2212 ◦<br><sub>On Saturday mornings, kids in bright jerseys chase**[ the]**</sub><br>**soccer** 0.2159 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub> |
| L14 | **carrot** 0.4540<br><sub>A raw carrot crunches loudly, while**[ a]**</sub><br>**kite** 0.4512 ◦<br><sub>A long tail of ribbons trails behind**[ the]**</sub><br>**tractor** 0.4491<br><sub>A tractor pulls**[ a]**</sub> | **seesaw** 0.1854<br><sub>Big brothers sometimes hold the seesaw down to tease**[ little]**</sub><br>**harp** 0.1626<br><sub>In a grand concert hall, the golden harp stands beside**[ the]**</sub><br>**cello** 0.1574<br><sub>In a string quartet, the cello sits beside**[ the]**</sub> |
| L21 | **sofa** 0.4104 ◦<br><sub>Another name for**[ a]**</sub><br>**submarine** 0.4020 ◦<br><sub>A tall tower**[ called]**</sub><br>**lamp** 0.3986 ◦<br><sub>Next to**[ the]**</sub> | **checkers** 0.1079 ◦<br><sub>Twelve round, flat pieces of one color belong**[ to]**</sub><br>**banana** 0.1054<br><sub>In cartoons, someone always slips on a banana peel left on**[ the]**</sub><br>**xylophone** 0.1020<br><sub>Alphabet books often use the xylophone for**[ the]**</sub> |
| L27 | **submarine** 0.3532 ◦<br><sub>A tall tower**[ called]**</sub><br>**flute** 0.3412<br><sub>A tiny flute**[ called]**</sub><br>**peach** 0.3410 ◦<br><sub>A deep groove runs down one side**[ of]**</sub> | **ambulance** 0.0814<br><sub>The word on the front of an ambulance is printed backward for mirrors**[.]**</sub><br>**owl** 0.0812<br><sub>An owl hoots softly from the treetops to call**[ to]**</sub><br>**doll** 0.0804<br><sub>A doll**[ has]**</sub> |

</details>

<details open><summary><b>004</b> <sub>token 49 · position 48 · id 8759</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.3074<br><sub>A violin is small and wooden, with**[ four]**</sub><br>**chair** 0.3012<br><sub>A chair has**[ four]**</sub><br>**baseball** 0.2991<br><sub>On a sandy baseball diamond, runners race around**[ four]**</sub> | **chair** 0.2106<br><sub>A chair has**[ four]**</sub><br>**violin** 0.1964<br><sub>A violin is small and wooden, with**[ four]**</sub><br>**pinwheel** 0.1914 ◦<br><sub>**[Four]**</sub> |
| L14 | **chair** 0.3497<br><sub>A chair has**[ four]**</sub><br>**violin** 0.3445<br><sub>A violin is small and wooden, with**[ four]**</sub><br>**chess** 0.3439 ◦<br><sub>Uncles and**[ nie]**</sub> | **chair** 0.1715<br><sub>A chair has**[ four]**</sub><br>**pinwheel** 0.1695 ◦<br><sub>**[Four]**</sub><br>**chess** 0.1674<br><sub>A chess board has sixty**[-four]**</sub> |
| L21 | **tennis** 0.4917<br><sub>Scoring in tennis uses odd words like love, deuce, and**[ advantage]**</sub><br>**xylophone** 0.4879<br><sub>Alphabet books often use the xylophone for the hard letter**[ X]**</sub><br>**pinwheel** 0.4806 ◦<br><sub>**[Four]**</sub> | **pinwheel** 0.2504 ◦<br><sub>**[Four]**</sub><br>**sandcastle** 0.2479<br><sub>The tallest sandcastle ever built rose higher than a**[ four]**</sub><br>**chair** 0.2146<br><sub>A chair has**[ four]**</sub> |
| L27 | **owl** 0.5577<br><sub>An owl hoots softly from the treetops to call to its**[ mate]**</sub><br>**golf** 0.5460<br><sub>Grandpa rides a little cart around the golf course with his**[ friends]**</sub><br>**submarine** 0.5452<br><sub>A submarine uses sound waves called sonar to find its way**[ underwater]**</sub> | **xylophone** 0.1488<br><sub>Alphabet books often use the xylophone for the hard letter**[ X]**</sub><br>**pinwheel** 0.1452 ◦<br><sub>**[Four]**</sub><br>**chair** 0.1301<br><sub>A chair has**[ four]**</sub> |

</details>

<details><summary><b>.</b> <sub>token 50 · position 49 · id 13</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **eagle** 0.5235<br><sub>From far up in the sky, an eagle can spot a tiny rabbit**[.]**</sub><br>**peach** 0.4537<br><sub>An old Japanese tale tells of a peach that held a tiny baby boy**[.]**</sub><br>**broccoli** 0.4412<br><sub>A cup of broccoli has as much vitamin C as an orange**[.]**</sub> | **eagle** 0.2564<br><sub>From far up in the sky, an eagle can spot a tiny rabbit**[.]**</sub><br>**badminton** 0.2153 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**soccer** 0.2015 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub> |
| L14 | **tiger** 0.4647<br><sub>A tiger moves quietly through the tall grass on soft padded feet**[.]**</sub><br>**monkey** 0.4565<br><sub>A playful monkey leaps from branch to branch high above the ground**[.]**</sub><br>**balloon** 0.4507<br><sub>Little ones giggle and chase a runaway balloon across the backyard**[.]**</sub> | **soccer** 0.1580 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**chess** 0.1473 ◦<br><sub>A computer first beat the world champion**[ at]**</sub><br>**badminton** 0.1428 ◦<br><sub>Cousins laugh while**[ chasing]**</sub> |
| L21 | **canoe** 0.3464<br><sub>Two people paddle on opposite sides to keep the canoe moving straight**[.]**</sub><br>**tennis** 0.3391<br><sub>Ball kids run onto the court to fetch every loose tennis ball**[.]**</sub><br>**whistle** 0.3382<br><sub>A coach uses a whistle to start and stop every drill**[.]**</sub> | **chess** 0.1817<br><sub>Uncles and nieces play chess by the fireplace on snowy after**[no]**</sub><br>**canoe** 0.1557<br><sub>Two people paddle on opposite sides to keep the canoe moving straight**[.]**</sub><br>**kite** 0.1554 ◦<br><sub>Families pack snacks and spend windy after**[no]**</sub> |
| L27 | **chess** 0.2757<br><sub>Uncles and nieces play chess by the fireplace on snowy after**[no]**</sub><br>**pinwheel** 0.2614<br><sub>People have made a pinwheel from paper and pins for hundreds**[ of]**</sub><br>**skating** 0.2538<br><sub>The earliest skating blades were carved from animal bones thousands**[ of]**</sub> | **chess** 0.2134<br><sub>Uncles and nieces play chess by the fireplace on snowy after**[no]**</sub><br>**pinwheel** 0.1972<br><sub>People have made a pinwheel from paper and pins for hundreds**[ of]**</sub><br>**trampoline** 0.1952 ◦<br><sub>Parents remind kids that only one jumper at**[ a]**</sub> |

</details>

### Word by word: the reply

<details><summary><b>As</b> <sub>token 56 · position 55 · id 2170</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.6307 ◦<br><sub>**[As]**</sub><br>**violin** 0.4745 ◦<br><sub>As**[ the]**</sub><br>**ambulance** 0.4286 ◦<br><sub>**[During]**</sub> | **violin** 0.4905 ◦<br><sub>**[As]**</sub><br>**van** 0.2742<br><sub>An ice cream van plays a cheerful tune**[ as]**</sub><br>**violin** 0.2541 ◦<br><sub>As**[ the]**</sub> |
| L14 | **violin** 0.4397 ◦<br><sub>**[As]**</sub><br>**violin** 0.4138 ◦<br><sub>As**[ the]**</sub><br>**baseball** 0.3969<br><sub>The batter swings a wooden bat to hit the baseball**[ as]**</sub> | **violin** 0.3696 ◦<br><sub>**[As]**</sub><br>**baseball** 0.2848<br><sub>The batter swings a wooden bat to hit the baseball**[ as]**</sub><br>**violin** 0.2447 ◦<br><sub>As**[ the]**</sub> |
| L21 | **van** 0.4489<br><sub>An ice cream van plays a cheerful tune**[ as]**</sub><br>**penguin** 0.4245 ◦<br><sub>Children giggle**[ as]**</sub><br>**pinwheel** 0.4236 ◦<br><sub>Toddlers squeal with delight**[ as]**</sub> | **koala** 0.3436<br><sub>Sharp curved claws help the koala grip tree trunks**[ as]**</sub><br>**penguin** 0.3372 ◦<br><sub>Children giggle**[ as]**</sub><br>**violin** 0.3315 ◦<br><sub>**[As]**</sub> |
| L27 | **van** 0.4010<br><sub>An ice cream van plays a cheerful tune**[ as]**</sub><br>**pinwheel** 0.3682 ◦<br><sub>Toddlers squeal with delight**[ as]**</sub><br>**penguin** 0.3573 ◦<br><sub>Children giggle**[ as]**</sub> | **koala** 0.2481<br><sub>Sharp curved claws help the koala grip tree trunks**[ as]**</sub><br>**van** 0.2393<br><sub>An ice cream van plays a cheerful tune**[ as]**</sub><br>**pinwheel** 0.2181 ◦<br><sub>Toddlers squeal with delight**[ as]**</sub> |

</details>

<details><summary><b>the</b> <sub>token 57 · position 56 · id 279</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.7145 ◦<br><sub>As**[ the]**</sub><br>**monkey** 0.5989 ◦<br><sub>Little ones laugh as**[ the]**</sub><br>**pinwheel** 0.5982 ◦<br><sub>Toddlers squeal with delight as**[ the]**</sub> | **violin** 0.5204 ◦<br><sub>As**[ the]**</sub><br>**monkey** 0.2693 ◦<br><sub>Little ones laugh as**[ the]**</sub><br>**train** 0.2664 ◦<br><sub>Children wave from the bridge as**[ the]**</sub> |
| L14 | **violin** 0.5790 ◦<br><sub>As**[ the]**</sub><br>**airplane** 0.5628 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**monkey** 0.5622 ◦<br><sub>Little ones laugh as**[ the]**</sub> | **violin** 0.3152 ◦<br><sub>As**[ the]**</sub><br>**airplane** 0.2189 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**pinwheel** 0.2149 ◦<br><sub>Toddlers squeal with delight as**[ the]**</sub> |
| L21 | **airplane** 0.5121 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**truck** 0.5013 ◦<br><sub>With a loud beep,**[ the]**</sub><br>**hippo** 0.4656 ◦<br><sub>At night,**[ the]**</sub> | **truck** 0.2828 ◦<br><sub>With a loud beep,**[ the]**</sub><br>**airplane** 0.2655 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**saxophone** 0.2297<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub> |
| L27 | **airplane** 0.4299 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**truck** 0.4227 ◦<br><sub>With a loud beep,**[ the]**</sub><br>**hippo** 0.3977 ◦<br><sub>At night,**[ the]**</sub> | **truck** 0.2145 ◦<br><sub>With a loud beep,**[ the]**</sub><br>**airplane** 0.2084 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**saxophone** 0.1827<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub> |

</details>

<details><summary><b>neon</b> <sub>token 58 · position 57 · id 47752</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **bowling** 0.4549<br><sub>Friends celebrate birthdays at bowling parties with music and flashing**[ lights]**</sub><br>**robot** 0.4216<br><sub>A toy robot has a boxy metal body, bright**[ lights]**</sub><br>**motorcycle** 0.4149 ◦<br><sub>Shiny**[ chrome]**</sub> | **bowling** 0.2853<br><sub>Friends celebrate birthdays at bowling parties with music and flashing**[ lights]**</sub><br>**bowling** 0.1985<br><sub>Friends celebrate birthdays at bowling parties with music and**[ flashing]**</sub><br>**robot** 0.1954<br><sub>A toy robot has a boxy metal body, bright**[ lights]**</sub> |
| L14 | **piano** 0.4299<br><sub>On a concert stage, the shiny black piano waits under bright**[ lights]**</sub><br>**piano** 0.4273<br><sub>On a concert stage, the shiny black piano waits under**[ bright]**</sub><br>**kangaroo** 0.4262<br><sub>Out in the dry Australian outback, a kangaroo bounds over**[ red]**</sub> | **bowling** 0.2264<br><sub>Friends celebrate birthdays at bowling parties with music and flashing**[ lights]**</sub><br>**robot** 0.2015<br><sub>A toy robot has a boxy metal body, bright**[ lights]**</sub><br>**saxophone** 0.1960 ◦<br><sub>On late**[-night]**</sub> |
| L21 | **bowling** 0.3939<br><sub>Friends celebrate birthdays at bowling parties with music and**[ flashing]**</sub><br>**motorcycle** 0.3318<br><sub>Police officers patrol the highway on a motorcycle with**[ flashing]**</sub><br>**piano** 0.3295<br><sub>On a concert stage, the shiny black piano waits under**[ bright]**</sub> | **bowling** 0.2799<br><sub>Friends celebrate birthdays at bowling parties with music and**[ flashing]**</sub><br>**bowling** 0.2529<br><sub>Friends celebrate birthdays at bowling parties with music and flashing**[ lights]**</sub><br>**saxophone** 0.2199 ◦<br><sub>On late-night city streets**[,]**</sub> |
| L27 | **bowling** 0.3581<br><sub>Friends celebrate birthdays at bowling parties with music and**[ flashing]**</sub><br>**motorcycle** 0.3138<br><sub>Police officers patrol the highway on a motorcycle with flashing**[ blue]**</sub><br>**motorcycle** 0.3058<br><sub>Police officers patrol the highway on a motorcycle with**[ flashing]**</sub> | **bowling** 0.2454<br><sub>Friends celebrate birthdays at bowling parties with music and**[ flashing]**</sub><br>**bowling** 0.1996<br><sub>Friends celebrate birthdays at bowling parties with music and flashing**[ lights]**</sub><br>**motorcycle** 0.1621<br><sub>Police officers patrol the highway on a motorcycle with**[ flashing]**</sub> |

</details>

<details><summary><b>-l</b> <sub>token 59 · position 58 · id 2922</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **duck** 0.4682<br><sub>On the village pond, a duck paddles among the**[ l]**</sub><br>**submarine** 0.4442<br><sub>Museum visitors can climb inside a real submarine and see its narrow**[ b]**</sub><br>**puzzle** 0.4327 ◦<br><sub>Grandma keeps a half**[-f]**</sub> | **duck** 0.2505<br><sub>On the village pond, a duck paddles among the**[ l]**</sub><br>**puzzle** 0.2482 ◦<br><sub>Grandma keeps a half**[-f]**</sub><br>**flamingo** 0.2457<br><sub>Large flocks of flamingo birds gather around warm, salty lakes and**[ l]**</sub> |
| L14 | **puzzle** 0.4840 ◦<br><sub>Grandma keeps a half**[-f]**</sub><br>**truck** 0.4837 ◦<br><sub>Drivers of a long**[-h]**</sub><br>**basketball** 0.4714<br><sub>Fans leap up when a basketball star slam**[-d]**</sub> | **puzzle** 0.3265 ◦<br><sub>Grandma keeps a half**[-f]**</sub><br>**baseball** 0.3175<br><sub>A leather glove helps a baseball fielder catch a fast**[-f]**</sub><br>**truck** 0.3002 ◦<br><sub>Drivers of a long**[-h]**</sub> |
| L21 | **potato** 0.4942<br><sub>A potato is**[ l]**</sub><br>**monkey** 0.4931<br><sub>The zoo gives every monkey ropes,**[ l]**</sub><br>**flamingo** 0.4854<br><sub>Large flocks of flamingo birds gather around warm, salty lakes and**[ l]**</sub> | **potato** 0.4109<br><sub>A potato is**[ l]**</sub><br>**monkey** 0.3847<br><sub>The zoo gives every monkey ropes,**[ l]**</sub><br>**swimming** 0.3665 ◦<br><sub>**[L]**</sub> |
| L27 | **potato** 0.4319<br><sub>A potato is**[ l]**</sub><br>**monkey** 0.4132<br><sub>The zoo gives every monkey ropes,**[ l]**</sub><br>**flamingo** 0.4070<br><sub>Large flocks of flamingo birds gather around warm, salty lakes and**[ l]**</sub> | **potato** 0.4188<br><sub>A potato is**[ l]**</sub><br>**monkey** 0.3953<br><sub>The zoo gives every monkey ropes,**[ l]**</sub><br>**truck** 0.3912<br><sub>A fire truck carries**[ l]**</sub> |

</details>

<details><summary><b>it</b> <sub>token 60 · position 59 · id 275</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **piano** 0.4870<br><sub>On a concert stage, the shiny black piano waits under bright**[ lights]**</sub><br>**bowling** 0.4586<br><sub>Friends celebrate birthdays at bowling parties with music and flashing**[ lights]**</sub><br>**robot** 0.4437<br><sub>A toy robot has a boxy metal body, bright**[ lights]**</sub> | **piano** 0.2906<br><sub>On a concert stage, the shiny black piano waits under bright**[ lights]**</sub><br>**bowling** 0.2815<br><sub>Friends celebrate birthdays at bowling parties with music and flashing**[ lights]**</sub><br>**robot** 0.2673<br><sub>A toy robot has a boxy metal body, bright**[ lights]**</sub> |
| L14 | **gorilla** 0.5165 ◦<br><sub>Deep in the mist**[y]**</sub><br>**panda** 0.4899 ◦<br><sub>High in the mist**[y]**</sub><br>**piano** 0.4626<br><sub>On a concert stage, the shiny black piano waits under bright**[ lights]**</sub> | **piano** 0.2623<br><sub>On a concert stage, the shiny black piano waits under bright**[ lights]**</sub><br>**bowling** 0.2602<br><sub>Friends celebrate birthdays at bowling parties with music and flashing**[ lights]**</sub><br>**saxophone** 0.2556 ◦<br><sub>On late**[-night]**</sub> |
| L21 | **gorilla** 0.4184 ◦<br><sub>Deep in the mist**[y]**</sub><br>**panda** 0.3980 ◦<br><sub>High in the mist**[y]**</sub><br>**motorcycle** 0.3966 ◦<br><sub>Police officers patrol**[ the]**</sub> | **saxophone** 0.2794 ◦<br><sub>On late-night city streets**[,]**</sub><br>**saxophone** 0.2578 ◦<br><sub>On late-night**[ city]**</sub><br>**saxophone** 0.2535<br><sub>On late-night city streets, a saxophone solo drifts**[ from]**</sub> |
| L27 | **gorilla** 0.3555 ◦<br><sub>Deep in the mist**[y]**</sub><br>**violin** 0.3552 ◦<br><sub>On a busy**[ city]**</sub><br>**motorcycle** 0.3551 ◦<br><sub>Police officers patrol**[ the]**</sub> | **violin** 0.2243 ◦<br><sub>On a busy**[ city]**</sub><br>**saxophone** 0.2177 ◦<br><sub>On late-night city streets**[,]**</sub><br>**motorcycle** 0.2158 ◦<br><sub>Police officers patrol**[ the]**</sub> |

</details>

<details><summary><b>city</b> <sub>token 61 · position 60 · id 3363</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.7401 ◦<br><sub>On a busy**[ city]**</sub><br>**saxophone** 0.6917 ◦<br><sub>On late-night**[ city]**</sub><br>**bus** 0.6688 ◦<br><sub>In the**[ city]**</sub> | **violin** 0.5830 ◦<br><sub>On a busy**[ city]**</sub><br>**saxophone** 0.5401 ◦<br><sub>On late-night**[ city]**</sub><br>**bus** 0.5333 ◦<br><sub>In the**[ city]**</sub> |
| L14 | **violin** 0.6499 ◦<br><sub>On a busy**[ city]**</sub><br>**saxophone** 0.6444 ◦<br><sub>On late-night**[ city]**</sub><br>**bus** 0.5755 ◦<br><sub>In the**[ city]**</sub> | **violin** 0.4205 ◦<br><sub>On a busy**[ city]**</sub><br>**saxophone** 0.4080 ◦<br><sub>On late-night**[ city]**</sub><br>**bus** 0.3641 ◦<br><sub>In the**[ city]**</sub> |
| L21 | **saxophone** 0.5514 ◦<br><sub>On late-night**[ city]**</sub><br>**violin** 0.5346 ◦<br><sub>On a busy**[ city]**</sub><br>**bus** 0.4590 ◦<br><sub>In the**[ city]**</sub> | **saxophone** 0.5410 ◦<br><sub>On late-night**[ city]**</sub><br>**violin** 0.5210 ◦<br><sub>On a busy**[ city]**</sub><br>**bus** 0.4624 ◦<br><sub>In the**[ city]**</sub> |
| L27 | **violin** 0.4918 ◦<br><sub>On a busy**[ city]**</sub><br>**saxophone** 0.4662 ◦<br><sub>On late-night**[ city]**</sub><br>**bus** 0.3895 ◦<br><sub>In the**[ city]**</sub> | **violin** 0.4294 ◦<br><sub>On a busy**[ city]**</sub><br>**saxophone** 0.3866 ◦<br><sub>On late-night**[ city]**</sub><br>**bus** 0.3422 ◦<br><sub>In the**[ city]**</sub> |

</details>

<details><summary><b>streets</b> <sub>token 62 · position 61 · id 14708</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **saxophone** 0.7392 ◦<br><sub>On late-night city**[ streets]**</sub><br>**taxi** 0.6779 ◦<br><sub>On busy downtown**[ streets]**</sub><br>**van** 0.5574 ◦<br><sub>On narrow neighborhood**[ streets]**</sub> | **saxophone** 0.5869 ◦<br><sub>On late-night city**[ streets]**</sub><br>**taxi** 0.4383 ◦<br><sub>On busy downtown**[ streets]**</sub><br>**accordion** 0.3253 ◦<br><sub>**[Street]**</sub> |
| L14 | **saxophone** 0.6255 ◦<br><sub>On late-night city**[ streets]**</sub><br>**taxi** 0.5872 ◦<br><sub>On busy downtown**[ streets]**</sub><br>**van** 0.5041 ◦<br><sub>On narrow neighborhood**[ streets]**</sub> | **saxophone** 0.3872 ◦<br><sub>On late-night city**[ streets]**</sub><br>**taxi** 0.3024 ◦<br><sub>On busy downtown**[ streets]**</sub><br>**van** 0.2248<br><sub>An ice cream van plays a cheerful tune as it drives down the**[ street]**</sub> |
| L21 | **saxophone** 0.4566 ◦<br><sub>On late-night city**[ streets]**</sub><br>**taxi** 0.4115 ◦<br><sub>On busy downtown**[ streets]**</sub><br>**bowling** 0.3761<br><sub>At the bowling alley, rows of glossy wooden**[ lanes]**</sub> | **saxophone** 0.4022 ◦<br><sub>On late-night city**[ streets]**</sub><br>**taxi** 0.3179 ◦<br><sub>On busy downtown**[ streets]**</sub><br>**van** 0.2386 ◦<br><sub>On narrow neighborhood**[ streets]**</sub> |
| L27 | **bowling** 0.3943<br><sub>At the bowling alley, rows of glossy wooden**[ lanes]**</sub><br>**saxophone** 0.3765 ◦<br><sub>On late-night city**[ streets]**</sub><br>**bus** 0.3510<br><sub>Inside the bus, rows of padded**[ seats]**</sub> | **saxophone** 0.2739 ◦<br><sub>On late-night city**[ streets]**</sub><br>**bowling** 0.2162<br><sub>At the bowling alley, rows of glossy wooden**[ lanes]**</sub><br>**taxi** 0.2061 ◦<br><sub>On busy downtown**[ streets]**</sub> |

</details>

<details><summary><b>blurred</b> <sub>token 63 · position 62 · id 73500</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **skating** 0.5748<br><sub>Figure skaters spin so fast during skating shows that they look like bl**[urs]**</sub><br>**train** 0.3568<br><sub>Children wave from the bridge as the train r**[umbles]**</sub><br>**violin** 0.3559 ◦<br><sub>As the bow gl**[ides]**</sub> | **skating** 0.5040<br><sub>Figure skaters spin so fast during skating shows that they look like bl**[urs]**</sub><br>**lion** 0.1856<br><sub>The sandy golden fur of a lion**[ blends]**</sub><br>**violin** 0.1718 ◦<br><sub>As the bow gl**[ides]**</sub> |
| L14 | **skating** 0.4628<br><sub>Figure skaters spin so fast during skating shows that they look like bl**[urs]**</sub><br>**train** 0.3977<br><sub>Children wave from the bridge as the train r**[umbles]**</sub><br>**tractor** 0.3968<br><sub>Out in the wheat fields, a tractor r**[umbles]**</sub> | **skating** 0.2941<br><sub>Figure skaters spin so fast during skating shows that they look like bl**[urs]**</sub><br>**lion** 0.1831<br><sub>The sandy golden fur of a lion**[ blends]**</sub><br>**airplane** 0.1754<br><sub>From the window seat, kids watch the airplane wing**[ slice]**</sub> |
| L21 | **skating** 0.4312<br><sub>Figure skaters spin so fast during skating shows that they look like bl**[urs]**</sub><br>**train** 0.4082<br><sub>Children wave from the bridge as the train r**[umbles]**</sub><br>**scooter** 0.3974<br><sub>Along the boardwalk, a scooter z**[ips]**</sub> | **skating** 0.3743<br><sub>Figure skaters spin so fast during skating shows that they look like bl**[urs]**</sub><br>**lion** 0.2723<br><sub>The sandy golden fur of a lion**[ blends]**</sub><br>**skating** 0.2517<br><sub>Figure skaters spin so fast during skating shows that they look like**[ bl]**</sub> |
| L27 | **scooter** 0.4649<br><sub>Along the boardwalk, a scooter z**[ips]**</sub><br>**train** 0.4482<br><sub>Children wave from the bridge as the train r**[umbles]**</sub><br>**robot** 0.3895<br><sub>A vacuum robot zoom**[s]**</sub> | **skating** 0.2531<br><sub>Figure skaters spin so fast during skating shows that they look like bl**[urs]**</sub><br>**scooter** 0.2384<br><sub>Along the boardwalk, a scooter z**[ips]**</sub><br>**train** 0.2287<br><sub>Children wave from the bridge as the train r**[umbles]**</sub> |

</details>

<details><summary><b>by</b> <sub>token 64 · position 63 · id 555</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **train** 0.5457<br><sub>Children wave from the bridge as the train rumbles**[ past]**</sub><br>**scooter** 0.5237<br><sub>Along the boardwalk, a scooter zips**[ past]**</sub><br>**canoe** 0.5094<br><sub>On a quiet river, a canoe glides**[ past]**</sub> | **train** 0.3969<br><sub>Children wave from the bridge as the train rumbles**[ past]**</sub><br>**scooter** 0.3756<br><sub>Along the boardwalk, a scooter zips**[ past]**</sub><br>**canoe** 0.3634<br><sub>On a quiet river, a canoe glides**[ past]**</sub> |
| L14 | **scooter** 0.4437<br><sub>Along the boardwalk, a scooter zips**[ past]**</sub><br>**scooter** 0.4404<br><sub>Along the boardwalk, a scooter zips past people strolling**[ by]**</sub><br>**train** 0.4289<br><sub>Children wave from the bridge as the train rumbles**[ past]**</sub> | **scooter** 0.2469<br><sub>Along the boardwalk, a scooter zips past people strolling**[ by]**</sub><br>**scooter** 0.2270<br><sub>Along the boardwalk, a scooter zips**[ past]**</sub><br>**marbles** 0.2151<br><sub>In toy shops, jars of marbles glitter**[ by]**</sub> |
| L21 | **scooter** 0.3948<br><sub>Along the boardwalk, a scooter zips past people strolling**[ by]**</sub><br>**train** 0.3556<br><sub>Children wave from the bridge as the train rumbles**[ past]**</sub><br>**scooter** 0.3532<br><sub>Along the boardwalk, a scooter zips**[ past]**</sub> | **scooter** 0.2807<br><sub>Along the boardwalk, a scooter zips past people strolling**[ by]**</sub><br>**marbles** 0.2156<br><sub>In toy shops, jars of marbles glitter**[ by]**</sub><br>**train** 0.2105<br><sub>Children wave from the bridge as the train rumbles**[ past]**</sub> |
| L27 | **train** 0.4291<br><sub>Children wave from the bridge as the train rumbles**[ past]**</sub><br>**scooter** 0.4230<br><sub>Along the boardwalk, a scooter zips past people strolling**[ by]**</sub><br>**scooter** 0.4099<br><sub>Along the boardwalk, a scooter zips**[ past]**</sub> | **scooter** 0.2219<br><sub>Along the boardwalk, a scooter zips past people strolling**[ by]**</sub><br>**marbles** 0.1931<br><sub>In toy shops, jars of marbles glitter**[ by]**</sub><br>**train** 0.1892<br><sub>Children wave from the bridge as the train rumbles**[ past]**</sub> |

</details>

<details><summary><b>,</b> <sub>token 65 · position 64 · id 11</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.5348 ◦<br><sub>As the bow glides across its strings**[,]**</sub><br>**saxophone** 0.4888 ◦<br><sub>On late-night city streets**[,]**</sub><br>**taxi** 0.4750 ◦<br><sub>On busy downtown streets**[,]**</sub> | **violin** 0.2813 ◦<br><sub>As the bow glides across its strings**[,]**</sub><br>**airplane** 0.1731 ◦<br><sub>Racing down the runway**[,]**</sub><br>**train** 0.1535<br><sub>Children wave from the bridge as the train rumbles past below them**[.]**</sub> |
| L14 | **airplane** 0.3960 ◦<br><sub>High above the clouds**[,]**</sub><br>**balloon** 0.3942 ◦<br><sub>High over the countryside**[,]**</sub><br>**violin** 0.3941 ◦<br><sub>As the bow glides across its strings**[,]**</sub> | **submarine** 0.1363<br><sub>Deep below the ocean waves, a submarine travels quietly through the dark**[.]**</sub><br>**canoe** 0.1276<br><sub>With gentle strokes, the canoe slips silently across the still water**[.]**</sub><br>**monkey** 0.1257 ◦<br><sub>Nimble hands and a curious face help**[ a]**</sub> |
| L21 | **submarine** 0.2511 ◦<br><sub>At the naval base**[,]**</sub><br>**taxi** 0.2492<br><sub>Inside the taxi**[,]**</sub><br>**rocket** 0.2491 ◦<br><sub>At the launch pad**[,]**</sub> | **submarine** 0.1587<br><sub>Deep below the ocean waves, a submarine travels quietly through the dark**[.]**</sub><br>**submarine** 0.1439 ◦<br><sub>At the naval base**[,]**</sub><br>**kite** 0.1394 ◦<br><sub>A long tail of ribbons trails**[ behind]**</sub> |
| L27 | **submarine** 0.2458 ◦<br><sub>At the naval base**[,]**</sub><br>**train** 0.2303 ◦<br><sub>At the station**[,]**</sub><br>**rocket** 0.2288 ◦<br><sub>With a mighty roar**[,]**</sub> | **submarine** 0.1255 ◦<br><sub>At the naval base**[,]**</sub><br>**swan** 0.0939<br><sub>In a famous ballet, every swan is played by**[ a]**</sub><br>**motorcycle** 0.0877 ◦<br><sub>Shiny chrome pipes and a roaring engine**[ make]**</sub> |

</details>

<details><summary><b>secret</b> <sub>token 66 · position 65 · id 6367</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **karate** 0.3580 ◦<br><sub>In a quiet practice hall,**[ kar]**</sub><br>**helicopter** 0.3463 ◦<br><sub>Over busy highways, a**[ news]**</sub><br>**chess** 0.3442 ◦<br><sub>In quiet parks,**[ old]**</sub> | **submarine** 0.1596<br><sub>Deep below the ocean waves, a submarine travels**[ quietly]**</sub><br>**submarine** 0.1582<br><sub>To dive, a submarine fills**[ special]**</sub><br>**submarine** 0.1440 ●<br><sub>Deep below the ocean waves, a**[ submarine]**</sub> |
| L14 | **karate** 0.3326 ◦<br><sub>In a quiet practice hall,**[ kar]**</sub><br>**parrot** 0.3177 ◦<br><sub>In**[ pirate]**</sub><br>**archery** 0.3169 ◦<br><sub>Steady breathing and a calm aim help**[ arch]**</sub> | **ambulance** 0.1624 ◦<br><sub>On**[ remote]**</sub><br>**karate** 0.1455 ◦<br><sub>In a quiet practice hall,**[ kar]**</sub><br>**parrot** 0.1392 ◦<br><sub>In**[ pirate]**</sub> |
| L21 | **submarine** 0.2895 ●<br><sub>Deep below the ocean waves, a**[ submarine]**</sub><br>**robot** 0.2860 ●<br><sub>On distant planets, a**[ robot]**</sub><br>**soccer** 0.2797 ●<br><sub>A professional**[ soccer]**</sub> | **owl** 0.1532 ◦<br><sub>**[Special]**</sub><br>**bowling** 0.1532 ◦<br><sub>**[Special]**</sub><br>**submarine** 0.1484 ●<br><sub>Deep below the ocean waves, a**[ submarine]**</sub> |
| L27 | **train** 0.3911 ◦<br><sub>Through hills and tunnels, a**[ freight]**</sub><br>**soccer** 0.3906 ●<br><sub>A professional**[ soccer]**</sub><br>**guitar** 0.3847 ◦<br><sub>In a rock band, the**[ electric]**</sub> | **train** 0.1232 ◦<br><sub>Through hills and tunnels, a**[ freight]**</sub><br>**helicopter** 0.1168 ◦<br><sub>A**[ rescue]**</sub><br>**ambulance** 0.1164 ◦<br><sub>On**[ remote]**</sub> |

</details>

<details><summary><b>agent</b> <sub>token 67 · position 66 · id 8479</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **golf** 0.4568 ◦<br><sub>An**[ astronaut]**</sub><br>**harmonica** 0.4568 ◦<br><sub>An**[ astronaut]**</sub><br>**motorcycle** 0.4504 ◦<br><sub>Police**[ officers]**</sub> | **motorcycle** 0.1795 ◦<br><sub>Police**[ officers]**</sub><br>**yo-yo** 0.1769 ◦<br><sub>Astr**[onaut]**</sub><br>**archery** 0.1552 ◦<br><sub>In old legends,**[ heroes]**</sub> |
| L14 | **yo-yo** 0.3410 ◦<br><sub>Astr**[onaut]**</sub><br>**robot** 0.3321 ●<br><sub>On distant planets, a**[ robot]**</sub><br>**golf** 0.3311 ◦<br><sub>An**[ astronaut]**</sub> | **golf** 0.1861<br><sub>On a green rolling course, golf players walk from**[ hole]**</sub><br>**surfing** 0.1530 ◦<br><sub>On the north shores of**[ island]**</sub><br>**yo-yo** 0.1434 ◦<br><sub>Astr**[onaut]**</sub> |
| L21 | **harmonica** 0.2745 ◦<br><sub>An**[ astronaut]**</sub><br>**golf** 0.2745 ◦<br><sub>An**[ astronaut]**</sub><br>**yo-yo** 0.2742 ◦<br><sub>Astr**[onaut]**</sub> | **yo-yo** 0.1553 ◦<br><sub>Astr**[onaut]**</sub><br>**violin** 0.1394 ◦<br><sub>Two curved openings shaped like the**[ letter]**</sub><br>**trampoline** 0.1292<br><sub>The first trampoline was inspired by the safety nets used by circus acrob**[ats]**</sub> |
| L27 | **strawberry** 0.2701<br><sub>Each strawberry carries**[ about]**</sub><br>**golf** 0.2698<br><sub>On a green rolling course, golf players walk from**[ hole]**</sub><br>**parrot** 0.2696<br><sub>In pirate stories, a parrot often sits on the**[ captain]**</sub> | **ambulance** 0.1321<br><sub>Children learn to call for an ambulance by dial**[ing]**</sub><br>**van** 0.1197<br><sub>On narrow neighborhood streets, a delivery van stops at**[ house]**</sub><br>**violin** 0.1049 ◦<br><sub>Two curved openings shaped like the**[ letter]**</sub> |

</details>

<details><summary><b>␣</b> <sub>token 68 · position 67 · id 220</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **penguin** 0.3918 ◦<br><sub>A hungry**[ p]**</sub><br>**penguin** 0.3872 ◦<br><sub>On slippery ice, a**[ p]**</sub><br>**penguin** 0.3814 ◦<br><sub>Like a tiny waiter in a tuxedo, the**[ p]**</sub> | **lion** 0.1203<br><sub>Inside its large zoo enclosure, the lion**[ n]**</sub><br>**archery** 0.1152 ◦<br><sub>In old legends, heroes**[ in]**</sub><br>**peach** 0.1147 ◦<br><sub>Grandma**[ b]**</sub> |
| L14 | **penguin** 0.3019 ◦<br><sub>At the aquarium, the**[ p]**</sub><br>**zebra** 0.3007 ◦<br><sub>A baby**[ z]**</sub><br>**zebra** 0.2986 ◦<br><sub>On the savanna, a**[ z]**</sub> | **submarine** 0.1197 ◦<br><sub>A tall tower**[ called]**</sub><br>**submarine** 0.1090<br><sub>A submarine uses sound waves**[ called]**</sub><br>**baseball** 0.1031<br><sub>A pitcher throws the baseball from a little hill called**[ the]**</sub> |
| L21 | **motorcycle** 0.4177 ◦<br><sub>The rider**[ of]**</sub><br>**train** 0.4076 ◦<br><sub>Before leaving the station,**[ the]**</sub><br>**submarine** 0.4012 ◦<br><sub>A tall tower**[ called]**</sub> | **parrot** 0.1465 ◦<br><sub>Two toes point forward and**[ two]**</sub><br>**xylophone** 0.1284<br><sub>Shorter bars on a xylophone make higher notes than the**[ long]**</sub><br>**yo-yo** 0.1210<br><sub>A famous yo-yo trick called walk the dog rolls**[ the]**</sub> |
| L27 | **parrot** 0.2789<br><sub>In pirate stories, a parrot often sits on the**[ captain]**</sub><br>**checkers** 0.2675<br><sub>A checkers board has red**[ and]**</sub><br>**motorcycle** 0.2660 ◦<br><sub>The rider**[ of]**</sub> | **parrot** 0.0937 ◦<br><sub>Two toes point forward and**[ two]**</sub><br>**ukulele** 0.0846<br><sub>A ukulele is a small, light string instrument with**[ just]**</sub><br>**pinwheel** 0.0737<br><sub>Four curled points meet at a pin in the pinwheel center**[.]**</sub> |

</details>

<details open><summary><b>001</b> <sub>token 69 · position 68 · id 4119</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **robot** 0.2667 ●<br><sub>On distant planets, a**[ robot]**</sub><br>**archery** 0.2588 ◦<br><sub>In old legends,**[ heroes]**</sub><br>**drum** 0.2582<br><sub>At the school concert, the drum**[ player]**</sub> | **carrot** 0.1023<br><sub>A raw carrot crunches loudly, while a cooked**[ one]**</sub><br>**violin** 0.1018 ◦<br><sub>In the orchestra, the**[ first]**</sub><br>**drum** 0.0968<br><sub>At the school concert, the drum player counts in the**[ first]**</sub> |
| L14 | **baseball** 0.2740<br><sub>A leather glove helps a baseball field**[er]**</sub><br>**submarine** 0.2728<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**train** 0.2556 ●<br><sub>Through hills and tunnels, a freight**[ train]**</sub> | **baseball** 0.1464<br><sub>A leather glove helps a baseball field**[er]**</sub><br>**canoe** 0.1083 ●<br><sub>With gentle strokes, the**[ canoe]**</sub><br>**carrot** 0.1050<br><sub>Eating a carrot gives the body vitamin**[ A]**</sub> |
| L21 | **airplane** 0.2390 ◦<br><sub>Racing down the runway**[,]**</sub><br>**airplane** 0.2383 ●<br><sub>Racing down the runway, the**[ airplane]**</sub><br>**airplane** 0.2369<br><sub>Racing down the runway, the airplane lifts its nose**[ and]**</sub> | **airplane** 0.1619 ◦<br><sub>Racing down the runway**[,]**</sub><br>**kangaroo** 0.1365<br><sub>Out in the dry Australian outback, a kangaroo**[ bounds]**</sub><br>**airplane** 0.1261 ◦<br><sub>Racing down the runway,**[ the]**</sub> |
| L27 | **airplane** 0.2810 ●<br><sub>Racing down the runway, the**[ airplane]**</sub><br>**helicopter** 0.2741 ●<br><sub>Over busy highways, a news**[ helicopter]**</sub><br>**cello** 0.2632<br><sub>On stage, the cello**[ player]**</sub> | **cello** 0.1829<br><sub>On stage, the cello**[ player]**</sub><br>**airplane** 0.1754 ●<br><sub>Racing down the runway, the**[ airplane]**</sub><br>**helicopter** 0.1512 ●<br><sub>Over busy highways, a news**[ helicopter]**</sub> |

</details>

<details><summary><b>'s</b> <sub>token 70 · position 69 · id 596</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.4328<br><sub>Tucked under the chin, the violin rests on the player**['s]**</sub><br>**parrot** 0.4217<br><sub>In pirate stories, a parrot often sits on the captain**['s]**</sub><br>**monkey** 0.4084<br><sub>Friends groom each other, and a monkey will pick bits from a friend**['s]**</sub> | **violin** 0.3174<br><sub>Tucked under the chin, the violin rests on the player**['s]**</sub><br>**monkey** 0.3166<br><sub>Friends groom each other, and a monkey will pick bits from a friend**['s]**</sub><br>**parrot** 0.2931<br><sub>In pirate stories, a parrot often sits on the captain**['s]**</sub> |
| L14 | **swan** 0.3895<br><sub>Snowy white feathers cover the swan, and**[ its]**</sub><br>**airplane** 0.3762 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**eagle** 0.3749<br><sub>Diving fast, the eagle snatches a fish from the river with**[ its]**</sub> | **archery** 0.2627 ◦<br><sub>Campers cheer when a friend**['s]**</sub><br>**monkey** 0.2508<br><sub>Friends groom each other, and a monkey will pick bits from a friend**['s]**</sub><br>**onion** 0.2495<br><sub>Chopping an onion releases a gas that makes people**['s]**</sub> |
| L21 | **airplane** 0.3756 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**swan** 0.3460<br><sub>Snowy white feathers cover the swan, and**[ its]**</sub><br>**eagle** 0.3425<br><sub>Diving fast, the eagle snatches a fish from the river with**[ its]**</sub> | **airplane** 0.2034 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**violin** 0.1833<br><sub>At folk dances, a lively violin tune gets everyone tapping**[ their]**</sub><br>**tiger** 0.1713<br><sub>A tiger moves quietly through the tall grass on**[ soft]**</sub> |
| L27 | **airplane** 0.3243 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**motorcycle** 0.2942 ◦<br><sub>Shiny chrome pipes and**[ a]**</sub><br>**trumpet** 0.2846 ◦<br><sub>Buzzing lips against the brass mouthpiece makes**[ the]**</sub> | **airplane** 0.1727 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**airplane** 0.1431 ◦<br><sub>Racing down the runway**[,]**</sub><br>**eagle** 0.1337<br><sub>Diving fast, the eagle snatches a fish from the river with**[ its]**</sub> |

</details>

<details><summary><b>eyes</b> <sub>token 71 · position 70 · id 6548</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **hippo** 0.5903<br><sub>To stay cool, a hippo rests in the water with only its**[ eyes]**</sub><br>**owl** 0.5525<br><sub>An owl has big round**[ eyes]**</sub><br>**onion** 0.4883<br><sub>Chopping an onion releases a gas that makes people's**[ eyes]**</sub> | **hippo** 0.4433<br><sub>To stay cool, a hippo rests in the water with only its**[ eyes]**</sub><br>**owl** 0.3947<br><sub>An owl has big round**[ eyes]**</sub><br>**onion** 0.3456<br><sub>Chopping an onion releases a gas that makes people's**[ eyes]**</sub> |
| L14 | **onion** 0.4436<br><sub>Chopping an onion releases a gas that makes people's**[ eyes]**</sub><br>**owl** 0.4391<br><sub>An owl has big round**[ eyes]**</sub><br>**zebra** 0.4275<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub> | **owl** 0.3118<br><sub>An owl has big round**[ eyes]**</sub><br>**onion** 0.3105<br><sub>Chopping an onion releases a gas that makes people's**[ eyes]**</sub><br>**doll** 0.2970<br><sub>Some kinds of doll have**[ eyes]**</sub> |
| L21 | **zebra** 0.3725<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**owl** 0.3252<br><sub>An owl has big round**[ eyes]**</sub><br>**onion** 0.3238<br><sub>Chopping an onion releases a gas that makes people's**[ eyes]**</sub> | **zebra** 0.3294<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**owl** 0.3259<br><sub>An owl has big round**[ eyes]**</sub><br>**doll** 0.3231<br><sub>Some kinds of doll have**[ eyes]**</sub> |
| L27 | **zebra** 0.2636<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**doll** 0.2550<br><sub>Some kinds of doll have**[ eyes]**</sub><br>**owl** 0.2509<br><sub>An owl has big round**[ eyes]**</sub> | **doll** 0.2099<br><sub>Some kinds of doll have**[ eyes]**</sub><br>**zebra** 0.1999<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**owl** 0.1930<br><sub>An owl has big round**[ eyes]**</sub> |

</details>

<details><summary><b>locked</b> <sub>token 72 · position 71 · id 16447</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **piano** 0.3076<br><sub>Inside a grand piano, felt hammers strike**[ tight]**</sub><br>**airplane** 0.2985 ◦<br><sub>Travelers**[ buckle]**</sub><br>**submarine** 0.2971<br><sub>From below the surface, the submarine crew pe**[eks]**</sub> | **hippo** 0.1937<br><sub>To stay cool, a hippo rests in the water with only its**[ eyes]**</sub><br>**owl** 0.1849<br><sub>An owl has big round**[ eyes]**</sub><br>**doll** 0.1480<br><sub>Some kinds of doll have eyes that**[ close]**</sub> |
| L14 | **boat** 0.3514 ◦<br><sub>Tall white sails**[ catch]**</sub><br>**submarine** 0.3436<br><sub>From below the surface, the submarine crew pe**[eks]**</sub><br>**canoe** 0.3400<br><sub>With gentle strokes, the canoe**[ slips]**</sub> | **airplane** 0.1636 ◦<br><sub>Travelers**[ buckle]**</sub><br>**zebra** 0.1504<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**shelf** 0.1482<br><sub>A shelf is a flat board**[ fixed]**</sub> |
| L21 | **lion** 0.2590<br><sub>The sandy golden fur of a lion**[ blends]**</sub><br>**robot** 0.2527<br><sub>A vacuum robot zoom**[s]**</sub><br>**zebra** 0.2440<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub> | **zebra** 0.1631<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**gymnastics** 0.1506 ◦<br><sub>Balancing on a narrow beam takes great**[ focus]**</sub><br>**lion** 0.1503<br><sub>The sandy golden fur of a lion**[ blends]**</sub> |
| L27 | **lion** 0.3228<br><sub>The sandy golden fur of a lion**[ blends]**</sub><br>**helicopter** 0.3165<br><sub>Over busy highways, a news helicopter h**[overs]**</sub><br>**puzzle** 0.3134<br><sub>Matching colors and shapes helps each puzzle piece**[ snap]**</sub> | **seesaw** 0.1762<br><sub>Handles at each end of the seesaw give riders something to**[ hold]**</sub><br>**koala** 0.1535<br><sub>Sharp curved claws help the koala**[ grip]**</sub><br>**lion** 0.1522<br><sub>The sandy golden fur of a lion**[ blends]**</sub> |

</details>

<details><summary><b>onto</b> <sub>token 73 · position 72 · id 8800</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **eagle** 0.4062<br><sub>From far up in the sky, an eagle can**[ spot]**</sub><br>**duck** 0.3482<br><sub>Tipping upside down, a duck reaches**[ for]**</sub><br>**penguin** 0.3360<br><sub>A hungry penguin dives deep**[ into]**</sub> | **eagle** 0.2377<br><sub>From far up in the sky, an eagle can**[ spot]**</sub><br>**zebra** 0.1720<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**eagle** 0.1604<br><sub>From far up in the sky, an eagle can spot**[ a]**</sub> |
| L14 | **rocket** 0.3700<br><sub>With a mighty roar, the rocket blasts off and climbs**[ toward]**</sub><br>**lamp** 0.3611<br><sub>On the desk, a small lamp shines**[ on]**</sub><br>**robin** 0.3606<br><sub>Tilting its head, the robin listens**[ for]**</sub> | **eagle** 0.1609<br><sub>From far up in the sky, an eagle can**[ spot]**</sub><br>**eagle** 0.1607 ◦<br><sub>Bird watchers use binoculars to follow**[ an]**</sub><br>**eagle** 0.1594<br><sub>From far up in the sky, an eagle can spot**[ a]**</sub> |
| L21 | **submarine** 0.2789<br><sub>From below the surface, the submarine crew peeks out**[ through]**</sub><br>**kite** 0.2775 ◦<br><sub>A long tail of ribbons trails**[ behind]**</sub><br>**saxophone** 0.2709<br><sub>On late-night city streets, a saxophone solo drifts**[ from]**</sub> | **submarine** 0.1677<br><sub>Deep below the ocean waves, a submarine travels quietly through the dark**[.]**</sub><br>**eagle** 0.1504<br><sub>From far up in the sky, an eagle can**[ spot]**</sub><br>**submarine** 0.1417<br><sub>From below the surface, the submarine crew peeks out through a periscope**[.]**</sub> |
| L27 | **truck** 0.3830 ◦<br><sub>With a loud beep**[,]**</sub><br>**violin** 0.3737 ◦<br><sub>As the bow glides**[ across]**</sub><br>**archery** 0.3706<br><sub>Campers cheer when a friend's archery arrow lands**[ near]**</sub> | **archery** 0.1529<br><sub>Steady breathing and a calm aim help archery shots**[ hit]**</sub><br>**archery** 0.1511<br><sub>Steady breathing and a calm aim help archery shots hit**[ the]**</sub><br>**archery** 0.1484<br><sub>Campers cheer when a friend's archery arrow lands near**[ the]**</sub> |

</details>

<details><summary><b>the</b> <sub>token 74 · position 73 · id 279</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **potato** 0.5686<br><sub>At the fair, kids hop in a potato sack race toward**[ the]**</sub><br>**eagle** 0.5670<br><sub>Near rivers and lakes, an eagle watches**[ the]**</sub><br>**ambulance** 0.5644<br><sub>Outside the emergency room, an ambulance parks beside**[ the]**</sub> | **eagle** 0.2559<br><sub>From far up in the sky, an eagle can spot**[ a]**</sub><br>**eagle** 0.2071<br><sub>Near rivers and lakes, an eagle watches**[ the]**</sub><br>**potato** 0.2052<br><sub>At the fair, kids hop in a potato sack race toward**[ the]**</sub> |
| L14 | **kite** 0.4691 ◦<br><sub>A long tail of ribbons trails behind**[ the]**</sub><br>**van** 0.4645 ◦<br><sub>Kids race outside when they hear**[ the]**</sub><br>**owl** 0.4459 ◦<br><sub>Campers listen quietly for**[ the]**</sub> | **saxophone** 0.2013<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**kite** 0.1741 ◦<br><sub>A long tail of ribbons trails behind**[ the]**</sub><br>**flamingo** 0.1504<br><sub>The pink color of a flamingo comes from**[ the]**</sub> |
| L21 | **saxophone** 0.4666<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**kite** 0.4310 ◦<br><sub>A long tail of ribbons trails behind**[ the]**</sub><br>**airplane** 0.4242 ◦<br><sub>Racing down the runway,**[ the]**</sub> | **saxophone** 0.2987<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**kite** 0.2352 ◦<br><sub>A long tail of ribbons trails behind**[ the]**</sub><br>**saxophone** 0.2241<br><sub>On late-night city streets, a saxophone solo drifts**[ from]**</sub> |
| L27 | **kite** 0.4046 ◦<br><sub>A long tail of ribbons trails behind**[ the]**</sub><br>**airplane** 0.4018 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**saxophone** 0.4000<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub> | **saxophone** 0.2399<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**badminton** 0.1833 ◦<br><sub>Cousins laugh while chasing**[ the]**</sub><br>**kite** 0.1833 ◦<br><sub>A long tail of ribbons trails behind**[ the]**</sub> |

</details>

<details><summary><b>fleeing</b> <sub>token 75 · position 74 · id 50387</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **balloon** 0.5428 ◦<br><sub>Little ones giggle and chase a**[ runaway]**</sub><br>**zebra** 0.4263<br><sub>When it senses trouble, a zebra kicks hard and runs**[ away]**</sub><br>**baseball** 0.4254<br><sub>A leather glove helps a baseball fielder catch a fast-f**[lying]**</sub> | **balloon** 0.3868 ◦<br><sub>Little ones giggle and chase a**[ runaway]**</sub><br>**zebra** 0.3385<br><sub>When it senses trouble, a zebra kicks hard and runs**[ away]**</sub><br>**dominoes** 0.2497 ◦<br><sub>Kids gasp as a whole room of**[ falling]**</sub> |
| L14 | **baseball** 0.4260<br><sub>A leather glove helps a baseball fielder catch a fast-f**[lying]**</sub><br>**balloon** 0.4082 ◦<br><sub>Little ones giggle and chase a**[ runaway]**</sub><br>**dominoes** 0.3485 ◦<br><sub>Kids gasp as a whole room of**[ falling]**</sub> | **baseball** 0.2425<br><sub>A leather glove helps a baseball fielder catch a fast-f**[lying]**</sub><br>**balloon** 0.2311 ◦<br><sub>Little ones giggle and chase a**[ runaway]**</sub><br>**dominoes** 0.1666 ◦<br><sub>Kids gasp as a whole room of**[ falling]**</sub> |
| L21 | **balloon** 0.3030 ◦<br><sub>Little ones giggle and chase a**[ runaway]**</sub><br>**lamp** 0.2784<br><sub>Long before electricity, an oil lamp burned with a small flick**[ering]**</sub><br>**baseball** 0.2762<br><sub>A leather glove helps a baseball fielder catch a fast-f**[lying]**</sub> | **balloon** 0.1705 ◦<br><sub>Little ones giggle and chase a**[ runaway]**</sub><br>**dominoes** 0.1616 ◦<br><sub>Kids gasp as a whole room of**[ falling]**</sub><br>**soccer** 0.1513 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub> |
| L27 | **balloon** 0.2941 ◦<br><sub>Little ones giggle and chase a**[ runaway]**</sub><br>**volleyball** 0.2789<br><sub>A powerful volleyball spike can shoot downward faster than a**[ speeding]**</sub><br>**airplane** 0.2733 ◦<br><sub>Racing down the runway,**[ the]**</sub> | **balloon** 0.1448 ◦<br><sub>Little ones giggle and chase a**[ runaway]**</sub><br>**saxophone** 0.1400 ◦<br><sub>On late-night city streets,**[ a]**</sub><br>**robot** 0.1332<br><sub>A toy robot has a box**[y]**</sub> |

</details>

<details><summary><b>figure</b> <sub>token 76 · position 75 · id 7216</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **ambulance** 0.3935<br><sub>Paramedics ride in the back of the ambulance to care for the**[ patient]**</sub><br>**eagle** 0.3871<br><sub>From far up in the sky, an eagle can spot a tiny**[ rabbit]**</sub><br>**swimming** 0.3575<br><sub>Kicking legs and pulling arms push a swimming**[ child]**</sub> | **skating** 0.2052 ◦<br><sub>**[Figure]**</sub><br>**taxi** 0.1693<br><sub>When someone waves from the curb, the taxi pulls over to pick**[ them]**</sub><br>**robin** 0.1682<br><sub>Tilting its head, the robin listens for worms**[ moving]**</sub> |
| L14 | **taxi** 0.3068 ◦<br><sub>Outside the airport, a long line of**[ people]**</sub><br>**duck** 0.3022<br><sub>A mother duck leads a**[ line]**</sub><br>**ambulance** 0.2976<br><sub>Paramedics ride in the back of the ambulance to care for the**[ patient]**</sub> | **skating** 0.1960 ◦<br><sub>**[Figure]**</sub><br>**potato** 0.1566<br><sub>French fries and mashed potato are both made from the same**[ vegetable]**</sub><br>**hippo** 0.1470<br><sub>A cheerful hippo often appears as a**[ character]**</sub> |
| L21 | **swan** 0.2424<br><sub>In a famous ballet, every swan is played by a**[ dancer]**</sub><br>**potato** 0.2384<br><sub>At the fair, kids hop in a potato sack race toward the finish**[ line]**</sub><br>**tiger** 0.2327 ◦<br><sub>Bold black stripes cross the orange**[ fur]**</sub> | **skating** 0.2325 ◦<br><sub>**[Figure]**</sub><br>**swan** 0.1552<br><sub>In a famous ballet, every swan is played by a**[ dancer]**</sub><br>**tiger** 0.1481 ◦<br><sub>Bold black stripes cross the orange**[ fur]**</sub> |
| L27 | **doll** 0.3739<br><sub>A nesting doll opens up to reveal smaller and smaller**[ copies]**</sub><br>**swan** 0.3637<br><sub>In a famous ballet, every swan is played by a**[ dancer]**</sub><br>**canoe** 0.3624 ◦<br><sub>Two people paddle on opposite**[ sides]**</sub> | **swan** 0.1782<br><sub>In a famous ballet, every swan is played by a**[ dancer]**</sub><br>**skating** 0.1356 ◦<br><sub>**[Figure]**</sub><br>**tiger** 0.1323 ◦<br><sub>Bold black stripes cross the orange**[ fur]**</sub> |

</details>

<details><summary><b>of</b> <sub>token 77 · position 76 · id 315</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **van** 0.4442 ◦<br><sub>Kids race outside when they hear the music**[ of]**</sub><br>**helicopter** 0.4240 ◦<br><sub>The loud whop-whop sound**[ of]**</sub><br>**accordion** 0.3975<br><sub>Straps hold the heavy accordion against the chest**[ of]**</sub> | **van** 0.2421 ◦<br><sub>Kids race outside when they hear the music**[ of]**</sub><br>**helicopter** 0.2377 ◦<br><sub>The loud whop-whop sound**[ of]**</sub><br>**balloon** 0.2206<br><sub>At birthday parties, a bright balloon bobs above the heads**[ of]**</sub> |
| L14 | **duck** 0.3619<br><sub>A mother duck leads a line**[ of]**</sub><br>**lion** 0.3590 ◦<br><sub>The sandy golden fur**[ of]**</sub><br>**helicopter** 0.3578 ◦<br><sub>The loud whop-whop sound**[ of]**</sub> | **zebra** 0.1956<br><sub>Large herds of zebra roam across the open grasslands**[ of]**</sub><br>**gorilla** 0.1782 ◦<br><sub>Deep in the misty mountain forests**[ of]**</sub><br>**lion** 0.1720 ◦<br><sub>The sandy golden fur**[ of]**</sub> |
| L21 | **accordion** 0.3215<br><sub>Straps hold the heavy accordion against the chest**[ of]**</sub><br>**owl** 0.3078<br><sub>An owl hoots softly from the treetops to call**[ to]**</sub><br>**motorcycle** 0.3050 ◦<br><sub>The rider**[ of]**</sub> | **accordion** 0.1592<br><sub>Straps hold the heavy accordion against the chest**[ of]**</sub><br>**bus** 0.1378<br><sub>A double-decker bus has a second floor**[ of]**</sub><br>**motorcycle** 0.1329 ◦<br><sub>The rider**[ of]**</sub> |
| L27 | **motorcycle** 0.3451 ◦<br><sub>The rider**[ of]**</sub><br>**helicopter** 0.3441 ◦<br><sub>On the roof**[ of]**</sub><br>**taxi** 0.3317 ◦<br><sub>The driver**[ of]**</sub> | **accordion** 0.1213<br><sub>Straps hold the heavy accordion against the chest**[ of]**</sub><br>**submarine** 0.1151 ◦<br><sub>At the naval base**[,]**</sub><br>**helicopter** 0.1148 ◦<br><sub>On the roof**[ of]**</sub> |

</details>

<details><summary><b>␣</b> <sub>token 78 · position 77 · id 220</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **zebra** 0.3411 ◦<br><sub>Large herds of**[ z]**</sub><br>**penguin** 0.3294 ◦<br><sub>On slippery ice, a**[ p]**</sub><br>**penguin** 0.3274 ◦<br><sub>Many kinds of**[ p]**</sub> | **seesaw** 0.1515<br><sub>Big brothers sometimes hold the seesaw down to tease**[ little]**</sub><br>**duck** 0.1359 ●<br><sub>A mother duck leads a line of fluffy**[ duck]**</sub><br>**onion** 0.1147 ◦<br><sub>Kids crinkle their noses at the strong smell of**[ a]**</sub> |
| L14 | **cello** 0.2716<br><sub>In a string quartet, the cello sits beside**[ the]**</sub><br>**owl** 0.2316<br><sub>An owl hoots softly from the treetops to call to**[ its]**</sub><br>**drum** 0.2271<br><sub>In the marching band, a bass drum booms at the front of**[ the]**</sub> | **cello** 0.1289<br><sub>In a string quartet, the cello sits beside**[ the]**</sub><br>**harmonica** 0.1103<br><sub>Each hole of a harmonica plays one note when blown and another**[ when]**</sub><br>**karate** 0.1091<br><sub>In a quiet practice hall, karate students bow before they begin**[ class]**</sub> |
| L21 | **motorcycle** 0.3450 ◦<br><sub>The rider**[ of]**</sub><br>**train** 0.3325 ◦<br><sub>Before leaving the station,**[ the]**</sub><br>**flute** 0.3300 ◦<br><sub>Held sideways,**[ the]**</sub> | **guitar** 0.1417<br><sub>Around the campfire, a guitar is passed from friend**[ to]**</sub><br>**strawberry** 0.1301 ◦<br><sub>At pick-your**[-]**</sub><br>**parrot** 0.1267 ◦<br><sub>Two toes point forward and**[ two]**</sub> |
| L27 | **guitar** 0.2537<br><sub>Around the campfire, a guitar is passed from friend**[ to]**</sub><br>**motorcycle** 0.2485 ◦<br><sub>The rider**[ of]**</sub><br>**pinwheel** 0.2471<br><sub>Four curled points meet at a pin in the pinwheel center**[.]**</sub> | **ukulele** 0.1227<br><sub>A ukulele is a small, light string instrument with**[ just]**</sub><br>**pinwheel** 0.1145<br><sub>Four curled points meet at a pin in the pinwheel center**[.]**</sub><br>**swimming** 0.0911 ◦<br><sub>Breaststroke, backstroke, butterfly, and freestyle are**[ the]**</sub> |

</details>

<details open><summary><b>004</b> <sub>token 79 · position 78 · id 8759</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.2775<br><sub>A violin is small and wooden, with**[ four]**</sub><br>**eagle** 0.2689<br><sub>From far up in the sky, an eagle can spot a tiny**[ rabbit]**</sub><br>**chair** 0.2602<br><sub>A chair has**[ four]**</sub> | **pinwheel** 0.1683 ◦<br><sub>**[Four]**</sub><br>**chair** 0.1646<br><sub>A chair has**[ four]**</sub><br>**violin** 0.1629<br><sub>A violin is small and wooden, with**[ four]**</sub> |
| L14 | **duck** 0.2495<br><sub>A mother duck leads a line of fluffy duck**[lings]**</sub><br>**baseball** 0.2377<br><sub>A leather glove helps a baseball fielder catch**[ a]**</sub><br>**eagle** 0.2336<br><sub>From far up in the sky, an eagle can spot a tiny**[ rabbit]**</sub> | **duck** 0.1198<br><sub>A mother duck leads a line of fluffy duck**[lings]**</sub><br>**balloon** 0.1037<br><sub>Little ones giggle and chase a runaway balloon across the backyard**[.]**</sub><br>**eagle** 0.1023<br><sub>From far up in the sky, an eagle can spot a tiny**[ rabbit]**</sub> |
| L21 | **guitar** 0.2631<br><sub>Around the campfire, a guitar is passed from friend to**[ friend]**</sub><br>**duck** 0.2614<br><sub>A mother duck leads a line of fluffy duck**[lings]**</sub><br>**badminton** 0.2575<br><sub>Cousins laugh while chasing the badminton bird**[ie]**</sub> | **duck** 0.1588<br><sub>A mother duck leads a line of fluffy duck**[lings]**</sub><br>**saxophone** 0.1330<br><sub>On late-night city streets, a saxophone solo drifts**[ from]**</sub><br>**saxophone** 0.1325<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub> |
| L27 | **monkey** 0.4177<br><sub>A playful monkey leaps from branch to**[ branch]**</sub><br>**motorcycle** 0.4079<br><sub>Shiny chrome pipes and a roaring engine make a motorcycle easy to**[ spot]**</sub><br>**owl** 0.4011<br><sub>An owl hoots softly from the treetops to call to its**[ mate]**</sub> | **koala** 0.1856<br><sub>Each young koala, called a jo**[ey]**</sub><br>**motorcycle** 0.1558<br><sub>Shiny chrome pipes and a roaring engine make a motorcycle easy to**[ spot]**</sub><br>**carrot** 0.1327 ◦<br><sub>Hundreds of years**[ ago]**</sub> |

</details>

<details><summary><b>,</b> <sub>token 80 · position 79 · id 11</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **eagle** 0.4622<br><sub>From far up in the sky, an eagle can spot a tiny rabbit**[.]**</sub><br>**swan** 0.4107<br><sub>Before takeoff, a swan runs across the water**[,]**</sub><br>**robin** 0.4060<br><sub>Tilting its head, the robin listens for worms moving under the grass**[.]**</sub> | **eagle** 0.2194<br><sub>From far up in the sky, an eagle can spot a tiny rabbit**[.]**</sub><br>**cello** 0.1560<br><sub>In a string quartet, the cello sits beside the viola**[ and]**</sub><br>**swan** 0.1519<br><sub>Snowy white feathers cover the swan**[,]**</sub> |
| L14 | **swan** 0.3538<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**canoe** 0.3230<br><sub>With gentle strokes, the canoe slips silently across the still water**[.]**</sub><br>**rhino** 0.3174<br><sub>Keepers gently scratch the rhino behind its ears**[,]**</sub> | **swan** 0.2218<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**rhino** 0.1832<br><sub>The horn of a rhino is made of keratin**[,]**</sub><br>**rhino** 0.1615<br><sub>Keepers gently scratch the rhino behind its ears**[,]**</sub> |
| L21 | **airplane** 0.3479 ◦<br><sub>Racing down the runway**[,]**</sub><br>**swan** 0.3143<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**swan** 0.2812<br><sub>Before takeoff, a swan runs across the water**[,]**</sub> | **swan** 0.2367<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**airplane** 0.2256 ◦<br><sub>Racing down the runway**[,]**</sub><br>**flute** 0.1784<br><sub>Small round holes run down the flute**[,]**</sub> |
| L27 | **airplane** 0.3386 ◦<br><sub>Racing down the runway**[,]**</sub><br>**swan** 0.2822<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**taxi** 0.2702<br><sub>In pretend play, one child drives the taxi**[ while]**</sub> | **airplane** 0.2105 ◦<br><sub>Racing down the runway**[,]**</sub><br>**swan** 0.1566<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**swan** 0.1416<br><sub>In a famous ballet, every swan is played by a**[ dancer]**</sub> |

</details>

<details><summary><b>whose</b> <sub>token 81 · position 80 · id 6832</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **swan** 0.4059<br><sub>Snowy white feathers cover the swan, and**[ its]**</sub><br>**archery** 0.3323 ◦<br><sub>Campers cheer when a friend**['s]**</sub><br>**submarine** 0.3315<br><sub>Museum visitors can climb inside a real submarine and see**[ its]**</sub> | **swan** 0.2165<br><sub>Snowy white feathers cover the swan, and**[ its]**</sub><br>**archery** 0.1960 ◦<br><sub>Campers cheer when a friend**['s]**</sub><br>**carrot** 0.1815<br><sub>Eating a carrot gives the body vitamin A,**[ which]**</sub> |
| L14 | **swan** 0.3780<br><sub>Snowy white feathers cover the swan, and**[ its]**</sub><br>**archery** 0.3185 ◦<br><sub>Campers cheer when a friend**['s]**</sub><br>**penguin** 0.3169<br><sub>Cartoons often show the penguin sliding down snowy hills with**[ its]**</sub> | **swan** 0.2191<br><sub>Snowy white feathers cover the swan, and**[ its]**</sub><br>**monkey** 0.2003<br><sub>Friends groom each other, and a monkey will pick bits from a friend**['s]**</sub><br>**archery** 0.1899 ◦<br><sub>Campers cheer when a friend**['s]**</sub> |
| L21 | **airplane** 0.3433 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**swan** 0.3360 ◦<br><sub>Black feathers and**[ a]**</sub><br>**motorcycle** 0.3321 ◦<br><sub>Shiny chrome pipes and**[ a]**</sub> | **saxophone** 0.1945<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**archery** 0.1501 ◦<br><sub>Campers cheer when a friend**['s]**</sub><br>**saxophone** 0.1496<br><sub>On late-night city streets, a saxophone solo drifts**[ from]**</sub> |
| L27 | **swan** 0.3255 ◦<br><sub>Black feathers and**[ a]**</sub><br>**motorcycle** 0.3158 ◦<br><sub>Shiny chrome pipes and**[ a]**</sub><br>**airplane** 0.3087 ◦<br><sub>Racing down the runway,**[ the]**</sub> | **saxophone** 0.1485<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**airplane** 0.1231 ◦<br><sub>Racing down the runway**[,]**</sub><br>**truck** 0.1231 ◦<br><sub>With a loud beep,**[ the]**</sub> |

</details>

<details><summary><b>encrypted</b> <sub>token 82 · position 81 · id 25461</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **bus** 0.3156<br><sub>Inside the bus, rows of**[ padded]**</sub><br>**duck** 0.2942<br><sub>A duck has a flat bill, webbed feet, and**[ waterproof]**</sub><br>**broccoli** 0.2933 ◦<br><sub>Parents often hide**[ chopped]**</sub> | **ambulance** 0.1382<br><sub>The word on the front of an ambulance is**[ printed]**</sub><br>**carrot** 0.1226<br><sub>A raw carrot crunches loudly, while a**[ cooked]**</sub><br>**kangaroo** 0.1198<br><sub>A big kangaroo can leap farther than the length of a**[ parked]**</sub> |
| L14 | **ambulance** 0.2936<br><sub>Children learn to call for an ambulance by dialing the**[ emergency]**</sub><br>**duck** 0.2927<br><sub>A duck has a flat bill, webbed feet, and**[ waterproof]**</sub><br>**hippo** 0.2903<br><sub>Zoo visitors can watch a hippo through an**[ underwater]**</sub> | **ambulance** 0.1536 ◦<br><sub>On**[ remote]**</sub><br>**robot** 0.1384 ●<br><sub>On distant planets, a**[ robot]**</sub><br>**duck** 0.1361<br><sub>A duck has a flat bill, webbed feet, and**[ waterproof]**</sub> |
| L21 | **ambulance** 0.3121<br><sub>Children learn to call for an ambulance by dialing the**[ emergency]**</sub><br>**zebra** 0.2909<br><sub>On the savanna, a zebra shows off its**[ striped]**</sub><br>**helicopter** 0.2637<br><sub>On the roof of the hospital, a helicopter lands on a**[ painted]**</sub> | **ambulance** 0.1713<br><sub>Children learn to call for an ambulance by dialing the**[ emergency]**</sub><br>**submarine** 0.1700<br><sub>A submarine uses sound waves**[ called]**</sub><br>**trumpet** 0.1580 ◦<br><sub>Buzzing lips against the brass mouthpiece makes**[ the]**</sub> |
| L27 | **ambulance** 0.2679<br><sub>Children learn to call for an ambulance by dialing the**[ emergency]**</sub><br>**zebra** 0.2487<br><sub>On the savanna, a zebra shows off its**[ striped]**</sub><br>**swan** 0.2484 ◦<br><sub>Black feathers and a**[ red]**</sub> | **ambulance** 0.1344<br><sub>Children learn to call for an ambulance by dialing the**[ emergency]**</sub><br>**truck** 0.1219 ◦<br><sub>With a loud beep,**[ the]**</sub><br>**submarine** 0.1189<br><sub>A submarine uses sound waves**[ called]**</sub> |

</details>

<details><summary><b>com</b> <sub>token 83 · position 82 · id 470</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **ambulance** 0.3464<br><sub>An ambulance has flashing red lights and a loud**[ s]**</sub><br>**airplane** 0.3287<br><sub>Pilots in the cockpit steer the airplane using many buttons and**[ d]**</sub><br>**submarine** 0.3261<br><sub>Museum visitors can climb inside a real submarine and see its narrow**[ b]**</sub> | **drum** 0.1644<br><sub>Long ago, the sound of a drum carried news**[ between]**</sub><br>**parrot** 0.1620<br><sub>Kids laugh when the family parrot copies the ringing of the**[ phone]**</sub><br>**submarine** 0.1608<br><sub>From below the surface, the submarine crew peeks out through a peris**[cope]**</sub> |
| L14 | **surfing** 0.3248 ◦<br><sub>Along sunny**[ co]**</sub><br>**doll** 0.3183<br><sub>In a cozy playroom, a doll sits in a tiny wooden**[ cr]**</sub><br>**parrot** 0.3182<br><sub>A parrot uses its**[ be]**</sub> | **scooter** 0.1573<br><sub>In many cities, an electric scooter can be rented with a**[ phone]**</sub><br>**rocket** 0.1525<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub><br>**tambourine** 0.1504<br><sub>Shaking the tambourine makes the little c**[ymb]**</sub> |
| L21 | **surfing** 0.2389 ◦<br><sub>Along sunny**[ co]**</sub><br>**whistle** 0.2275<br><sub>A tiny ball rattles inside the whistle to make its**[ tr]**</sub><br>**ambulance** 0.2245<br><sub>An ambulance has flashing red lights and a loud**[ s]**</sub> | **surfing** 0.1697 ◦<br><sub>Along sunny**[ co]**</sub><br>**corn** 0.1566 ●<br><sub>At summer cookouts, everyone gnaws buttery**[ corn]**</sub><br>**corn** 0.1540 ●<br><sub>On the wide open plains, tall**[ corn]**</sub> |
| L27 | **banjo** 0.1829<br><sub>At barn dances, a banjo keeps everyone**[ stom]**</sub><br>**eagle** 0.1802<br><sub>An eagle has broad wings, sharp talons, and a strong hooked**[ be]**</sub><br>**submarine** 0.1798<br><sub>A submarine uses sound waves called**[ son]**</sub> | **corn** 0.1172 ●<br><sub>On the wide open plains, tall**[ corn]**</sub><br>**helicopter** 0.1132<br><sub>The loud whop-whop sound of a helicopter**[ comes]**</sub><br>**corn** 0.1110 ●<br><sub>Each ear of**[ corn]**</sub> |

</details>

<details><summary><b>ms</b> <sub>token 84 · position 83 · id 1026</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **scooter** 0.3240<br><sub>In many cities, an electric scooter can be rented with a**[ phone]**</sub><br>**parrot** 0.3197<br><sub>Kids laugh when the family parrot copies the ringing of the**[ phone]**</sub><br>**helicopter** 0.2765 ◦<br><sub>Over busy highways, a**[ news]**</sub> | **scooter** 0.2196<br><sub>In many cities, an electric scooter can be rented with a**[ phone]**</sub><br>**parrot** 0.2006<br><sub>Kids laugh when the family parrot copies the ringing of the**[ phone]**</sub><br>**dominoes** 0.1467<br><sub>On park benches in the sun, neighbors slap down dominoes and**[ chat]**</sub> |
| L14 | **helicopter** 0.3193 ◦<br><sub>Over busy highways, a**[ news]**</sub><br>**scooter** 0.2797<br><sub>In many cities, an electric scooter can be rented with a**[ phone]**</sub><br>**parrot** 0.2777<br><sub>Kids laugh when the family parrot copies the ringing of the**[ phone]**</sub> | **helicopter** 0.1706 ◦<br><sub>Over busy highways, a**[ news]**</sub><br>**scooter** 0.1694<br><sub>In many cities, an electric scooter can be rented with a**[ phone]**</sub><br>**parrot** 0.1521 ◦<br><sub>At the pet shop, a**[ talking]**</sub> |
| L21 | **helicopter** 0.2641 ◦<br><sub>Over busy highways, a**[ news]**</sub><br>**submarine** 0.2220<br><sub>From below the surface, the submarine crew peeks out through a peris**[cope]**</sub><br>**parrot** 0.2139<br><sub>Kids laugh when the family parrot copies the ringing of the**[ phone]**</sub> | **helicopter** 0.1867 ◦<br><sub>Over busy highways, a**[ news]**</sub><br>**tuba** 0.1685 ◦<br><sub>Its low rumbling**[ voice]**</sub><br>**drum** 0.1453<br><sub>Long ago, the sound of a drum carried**[ news]**</sub> |
| L27 | **helicopter** 0.2134 ◦<br><sub>Over busy highways, a**[ news]**</sub><br>**submarine** 0.2018<br><sub>A submarine uses sound waves called son**[ar]**</sub><br>**ambulance** 0.1948 ◦<br><sub>When the s**[iren]**</sub> | **submarine** 0.1644<br><sub>A submarine uses sound waves called son**[ar]**</sub><br>**helicopter** 0.1406 ◦<br><sub>Over busy highways, a**[ news]**</sub><br>**submarine** 0.1289<br><sub>From below the surface, the submarine crew peeks out through a peris**[cope]**</sub> |

</details>

<details><summary><b>device</b> <sub>token 85 · position 84 · id 3756</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **trumpet** 0.4001 ◦<br><sub>Buzzing lips against the brass mouth**[piece]**</sub><br>**scooter** 0.3645<br><sub>In many cities, an electric scooter can be rented with a**[ phone]**</sub><br>**parrot** 0.3557<br><sub>Kids laugh when the family parrot copies the ringing of the**[ phone]**</sub> | **scooter** 0.2386<br><sub>In many cities, an electric scooter can be rented with a**[ phone]**</sub><br>**parrot** 0.2341<br><sub>Kids laugh when the family parrot copies the ringing of the**[ phone]**</sub><br>**trumpet** 0.1702 ◦<br><sub>Buzzing lips against the brass mouth**[piece]**</sub> |
| L14 | **archery** 0.3323<br><sub>Campers cheer when a friend's archery**[ arrow]**</sub><br>**saxophone** 0.3248 ●<br><sub>On late-night city streets, a sax**[ophone]**</sub><br>**ukulele** 0.3117 ●<br><sub>On the beaches of Hawaii, a ukule**[le]**</sub> | **swan** 0.1600<br><sub>Snowy white feathers cover the swan, and its long**[ neck]**</sub><br>**surfing** 0.1464<br><sub>A leash tied to the ankle keeps the surfing**[ board]**</sub><br>**saxophone** 0.1418 ●<br><sub>On late-night city streets, a sax**[ophone]**</sub> |
| L21 | **taxi** 0.3223<br><sub>Inside the taxi, a small**[ meter]**</sub><br>**saxophone** 0.3096 ●<br><sub>On late-night city streets, a sax**[ophone]**</sub><br>**trumpet** 0.2820 ◦<br><sub>Buzzing lips against the brass mouth**[piece]**</sub> | **taxi** 0.1889<br><sub>Inside the taxi, a small**[ meter]**</sub><br>**saxophone** 0.1587 ●<br><sub>On late-night city streets, a sax**[ophone]**</sub><br>**cello** 0.1553<br><sub>On stage, the cello player sits with the**[ instrument]**</sub> |
| L27 | **taxi** 0.3415<br><sub>Inside the taxi, a small**[ meter]**</sub><br>**saxophone** 0.2808 ●<br><sub>On late-night city streets, a sax**[ophone]**</sub><br>**lamp** 0.2742 ●<br><sub>On the desk, a small**[ lamp]**</sub> | **taxi** 0.2168<br><sub>Inside the taxi, a small**[ meter]**</sub><br>**trumpet** 0.1560 ◦<br><sub>Buzzing lips against the brass mouth**[piece]**</sub><br>**lamp** 0.1442 ●<br><sub>Long before electricity, an oil**[ lamp]**</sub> |

</details>

<details><summary><b>crack</b> <sub>token 86 · position 85 · id 17944</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **train** 0.4340<br><sub>Children wave from the bridge as the train**[ r]**</sub><br>**doll** 0.4236<br><sub>Long before plastic, a doll might be carved from wood or sewn from**[ r]**</sub><br>**tractor** 0.3979<br><sub>An old farm tractor pulls families along on a**[ b]**</sub> | **doll** 0.2849<br><sub>Long before plastic, a doll might be carved from wood or sewn from**[ r]**</sub><br>**harmonica** 0.2689 ◦<br><sub>Grandparents sometimes teach kids a simple tune on**[ the]**</sub><br>**tambourine** 0.2607 ◦<br><sub>In music class, the teacher hands each child a tamb**[our]**</sub> |
| L14 | **gorilla** 0.3203<br><sub>People are amazed at how gently a big gorilla**[ cr]**</sub><br>**saxophone** 0.3188<br><sub>On late-night city streets, a saxophone solo**[ drift]**</sub><br>**hippo** 0.3153<br><sub>At night, the hippo leaves the river to**[ gra]**</sub> | **rocket** 0.1836<br><sub>Bright flames shoot out from the bottom of a rocket at lif**[to]**</sub><br>**tambourine** 0.1803 ◦<br><sub>In music class, the teacher hands each child a tamb**[our]**</sub><br>**train** 0.1769<br><sub>Children wave from the bridge as the train**[ r]**</sub> |
| L21 | **parrot** 0.3870<br><sub>With its strong beak, the parrot**[ cracks]**</sub><br>**chair** 0.3208<br><sub>On the porch, an old rocking chair c**[reak]**</sub><br>**seesaw** 0.3111<br><sub>In older city parks, a wooden seesaw still c**[reak]**</sub> | **parrot** 0.3959<br><sub>With its strong beak, the parrot**[ cracks]**</sub><br>**chair** 0.2474<br><sub>On the porch, an old rocking chair c**[reak]**</sub><br>**seesaw** 0.2397<br><sub>In older city parks, a wooden seesaw still c**[reak]**</sub> |
| L27 | **gorilla** 0.4234<br><sub>People are amazed at how gently a big gorilla cr**[ad]**</sub><br>**whistle** 0.4225 ◦<br><sub>A tiny ball**[ ratt]**</sub><br>**chair** 0.4144<br><sub>On the porch, an old rocking chair c**[reak]**</sub> | **gorilla** 0.2849<br><sub>People are amazed at how gently a big gorilla cr**[ad]**</sub><br>**sofa** 0.2661 ◦<br><sub>The family**[ cudd]**</sub><br>**whistle** 0.2650 ◦<br><sub>A tiny ball**[ ratt]**</sub> |

</details>

<details><summary><b>led</b> <sub>token 87 · position 86 · id 839</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **tractor** 0.5035<br><sub>Out in the wheat fields, a tractor r**[umbles]**</sub><br>**chair** 0.4799<br><sub>On the porch, an old rocking chair creak**[s]**</sub><br>**train** 0.4586<br><sub>Children wave from the bridge as the train r**[umbles]**</sub> | **chair** 0.2571<br><sub>On the porch, an old rocking chair creak**[s]**</sub><br>**tractor** 0.2421<br><sub>Out in the wheat fields, a tractor r**[umbles]**</sub><br>**seesaw** 0.2079<br><sub>In older city parks, a wooden seesaw still c**[reak]**</sub> |
| L14 | **chair** 0.4322<br><sub>On the porch, an old rocking chair creak**[s]**</sub><br>**seesaw** 0.4152<br><sub>In older city parks, a wooden seesaw still creak**[s]**</sub><br>**tuba** 0.4142<br><sub>At the back of the band, the tuba r**[umbles]**</sub> | **chair** 0.2082<br><sub>On the porch, an old rocking chair creak**[s]**</sub><br>**seesaw** 0.2003<br><sub>In older city parks, a wooden seesaw still creak**[s]**</sub><br>**tuba** 0.1989<br><sub>At the back of the band, the tuba r**[umbles]**</sub> |
| L21 | **chair** 0.4311<br><sub>On the porch, an old rocking chair creak**[s]**</sub><br>**seesaw** 0.4091<br><sub>In older city parks, a wooden seesaw still creak**[s]**</sub><br>**tuba** 0.3848<br><sub>At the back of the band, the tuba r**[umbles]**</sub> | **chair** 0.2821<br><sub>On the porch, an old rocking chair creak**[s]**</sub><br>**seesaw** 0.2717<br><sub>In older city parks, a wooden seesaw still creak**[s]**</sub><br>**tuba** 0.2463<br><sub>At the back of the band, the tuba r**[umbles]**</sub> |
| L27 | **chair** 0.4361<br><sub>On the porch, an old rocking chair creak**[s]**</sub><br>**seesaw** 0.4269<br><sub>In older city parks, a wooden seesaw still creak**[s]**</sub><br>**tuba** 0.4152<br><sub>At the back of the band, the tuba r**[umbles]**</sub> | **chair** 0.2544<br><sub>On the porch, an old rocking chair creak**[s]**</sub><br>**seesaw** 0.2465<br><sub>In older city parks, a wooden seesaw still creak**[s]**</sub><br>**tuba** 0.2444<br><sub>At the back of the band, the tuba r**[umbles]**</sub> |

</details>

<details><summary><b>with</b> <sub>token 88 · position 87 · id 449</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **accordion** 0.6447<br><sub>Inside an accordion are hundreds of tiny metal reeds that buzz**[ with]**</sub><br>**trumpet** 0.5184<br><sub>Buzzing lips against the brass mouthpiece makes the trumpet ring**[ with]**</sub><br>**lamp** 0.4698<br><sub>Long before electricity, an oil lamp burned**[ with]**</sub> | **accordion** 0.4575<br><sub>Inside an accordion are hundreds of tiny metal reeds that buzz**[ with]**</sub><br>**trumpet** 0.2868<br><sub>Buzzing lips against the brass mouthpiece makes the trumpet ring**[ with]**</sub><br>**lamp** 0.2550<br><sub>Long before electricity, an oil lamp burned**[ with]**</sub> |
| L14 | **trumpet** 0.4660<br><sub>Buzzing lips against the brass mouthpiece makes the trumpet ring**[ with]**</sub><br>**accordion** 0.4512<br><sub>Inside an accordion are hundreds of tiny metal reeds that buzz**[ with]**</sub><br>**pinwheel** 0.4109 ◦<br><sub>Toddlers squeal**[ with]**</sub> | **trumpet** 0.2823<br><sub>Buzzing lips against the brass mouthpiece makes the trumpet ring**[ with]**</sub><br>**pinwheel** 0.2347 ◦<br><sub>Toddlers squeal**[ with]**</sub><br>**accordion** 0.2329<br><sub>Inside an accordion are hundreds of tiny metal reeds that buzz**[ with]**</sub> |
| L21 | **trumpet** 0.3895<br><sub>Buzzing lips against the brass mouthpiece makes the trumpet ring**[ with]**</sub><br>**accordion** 0.3602<br><sub>Inside an accordion are hundreds of tiny metal reeds that buzz**[ with]**</sub><br>**violin** 0.3569<br><sub>On a busy city sidewalk, a violin player fills the air**[ with]**</sub> | **trumpet** 0.1972<br><sub>Buzzing lips against the brass mouthpiece makes the trumpet ring**[ with]**</sub><br>**accordion** 0.1552<br><sub>Inside an accordion are hundreds of tiny metal reeds that buzz**[ with]**</sub><br>**robin** 0.1521<br><sub>Tilting its head, the robin listens**[ for]**</sub> |
| L27 | **trumpet** 0.3252<br><sub>Buzzing lips against the brass mouthpiece makes the trumpet ring**[ with]**</sub><br>**robin** 0.3186<br><sub>Tilting its head, the robin listens**[ for]**</sub><br>**accordion** 0.3124<br><sub>Inside an accordion are hundreds of tiny metal reeds that buzz**[ with]**</sub> | **trumpet** 0.1644<br><sub>Buzzing lips against the brass mouthpiece makes the trumpet ring**[ with]**</sub><br>**accordion** 0.1512<br><sub>Inside an accordion are hundreds of tiny metal reeds that buzz**[ with]**</sub><br>**checkers** 0.1338 ◦<br><sub>Little brothers**[ shout]**</sub> |

</details>

<details><summary><b>a</b> <sub>token 89 · position 88 · id 264</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **lamp** 0.5919<br><sub>Long before electricity, an oil lamp burned with**[ a]**</sub><br>**sofa** 0.5654<br><sub>At the furniture store, a new sofa sits on display with**[ a]**</sub><br>**taxi** 0.5572<br><sub>A city taxi is often painted yellow with**[ a]**</sub> | **lamp** 0.2473<br><sub>Long before electricity, an oil lamp burned with**[ a]**</sub><br>**accordion** 0.1794<br><sub>Inside an accordion are hundreds of tiny metal reeds that buzz**[ with]**</sub><br>**parrot** 0.1770<br><sub>Kids laugh when the family parrot copies the ringing of the**[ phone]**</sub> |
| L14 | **banjo** 0.4756<br><sub>On a front porch in the countryside, an old banjo plays**[ a]**</sub><br>**tuba** 0.4429<br><sub>In polka halls, a big tuba pumps out**[ a]**</sub><br>**harmonica** 0.4356<br><sub>An astronaut once carried a harmonica into space and played**[ a]**</sub> | **banjo** 0.1810<br><sub>On a front porch in the countryside, an old banjo plays**[ a]**</sub><br>**trumpet** 0.1543<br><sub>Buzzing lips against the brass mouthpiece makes the trumpet ring with**[ br]**</sub><br>**volleyball** 0.1461<br><sub>Crowds cheer as the volleyball flies back and forth in**[ a]**</sub> |
| L21 | **banjo** 0.3803<br><sub>On a front porch in the countryside, an old banjo plays**[ a]**</sub><br>**harmonica** 0.3697<br><sub>An astronaut once carried a harmonica into space and played**[ a]**</sub><br>**violin** 0.3673<br><sub>As the bow glides across its strings, the violin sings**[ a]**</sub> | **violin** 0.1531<br><sub>As the bow glides across its strings, the violin sings**[ a]**</sub><br>**banjo** 0.1481<br><sub>On a front porch in the countryside, an old banjo plays**[ a]**</sub><br>**apple** 0.1455 ◦<br><sub>Left out on the counter,**[ a]**</sub> |
| L27 | **banjo** 0.3332<br><sub>On a front porch in the countryside, an old banjo plays**[ a]**</sub><br>**robin** 0.3267<br><sub>Early in the morning, a robin sings**[ a]**</sub><br>**van** 0.3248<br><sub>An ice cream van plays**[ a]**</sub> | **banjo** 0.1708<br><sub>On a front porch in the countryside, an old banjo plays**[ a]**</sub><br>**van** 0.1518<br><sub>An ice cream van plays**[ a]**</sub><br>**robin** 0.1420<br><sub>Early in the morning, a robin sings**[ a]**</sub> |

</details>

<details><summary><b>desperate</b> <sub>token 90 · position 89 · id 28495</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **robin** 0.3776<br><sub>Early in the morning, a robin sings a**[ cheerful]**</sub><br>**robin** 0.3773 ◦<br><sub>Children leave bread crumbs on the windowsill for a**[ hungry]**</sub><br>**van** 0.3748<br><sub>An ice cream van plays a**[ cheerful]**</sub> | **robin** 0.1889 ◦<br><sub>Children leave bread crumbs on the windowsill for a**[ hungry]**</sub><br>**badminton** 0.1659 ◦<br><sub>In backyards everywhere, families string up a**[ bad]**</sub><br>**baseball** 0.1654 ◦<br><sub>Fans hold out gloves**[ hoping]**</sub> |
| L14 | **drum** 0.3349<br><sub>Wooden sticks with rounded tips beat the drum in a**[ steady]**</sub><br>**robin** 0.3290<br><sub>Early in the morning, a robin sings a**[ cheerful]**</sub><br>**van** 0.3151<br><sub>An ice cream van plays a**[ cheerful]**</sub> | **robin** 0.1672<br><sub>Early in the morning, a robin sings a**[ cheerful]**</sub><br>**van** 0.1622<br><sub>An ice cream van plays a**[ cheerful]**</sub><br>**flamingo** 0.1559<br><sub>The neck of a flamingo bends into a**[ graceful]**</sub> |
| L21 | **robin** 0.2989<br><sub>Early in the morning, a robin sings a**[ cheerful]**</sub><br>**ambulance** 0.2663<br><sub>An ambulance has flashing red lights and a**[ loud]**</sub><br>**van** 0.2651<br><sub>An ice cream van plays a**[ cheerful]**</sub> | **robin** 0.1892<br><sub>Early in the morning, a robin sings a**[ cheerful]**</sub><br>**archery** 0.1544 ◦<br><sub>Pulling the string back and letting go sends**[ an]**</sub><br>**submarine** 0.1414<br><sub>A submarine uses sound waves**[ called]**</sub> |
| L27 | **robin** 0.3339<br><sub>Early in the morning, a robin sings a**[ cheerful]**</sub><br>**van** 0.3121<br><sub>An ice cream van plays a**[ cheerful]**</sub><br>**violin** 0.2969<br><sub>As the bow glides across its strings, the violin sings a**[ sweet]**</sub> | **robin** 0.1541<br><sub>Early in the morning, a robin sings a**[ cheerful]**</sub><br>**archery** 0.1320 ◦<br><sub>Pulling the string back and letting go sends**[ an]**</sub><br>**ambulance** 0.1301<br><sub>At the fire station, an ambulance waits ready for the**[ next]**</sub> |

</details>

<details><summary><b>message</b> <sub>token 91 · position 90 · id 1984</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.3970<br><sub>As the bow glides across its strings, the violin sings a sweet**[ note]**</sub><br>**drum** 0.3690<br><sub>Long ago, the sound of a drum carried**[ news]**</sub><br>**trumpet** 0.3668<br><sub>Buzzing lips against the brass mouthpiece makes the trumpet ring with brassy**[ notes]**</sub> | **drum** 0.1987<br><sub>Long ago, the sound of a drum carried**[ news]**</sub><br>**drum** 0.1561<br><sub>Long ago, the sound of a drum carried news**[ between]**</sub><br>**kite** 0.1450 ◦<br><sub>Weather scientists once sent**[ a]**</sub> |
| L14 | **violin** 0.3306<br><sub>As the bow glides across its strings, the violin sings a sweet**[ note]**</sub><br>**robin** 0.3245<br><sub>Early in the morning, a robin sings a cheerful, bubbly**[ song]**</sub><br>**taxi** 0.3139<br><sub>A city taxi is often painted yellow with a**[ sign]**</sub> | **ostrich** 0.1747 ◦<br><sub>Despite the old**[ saying]**</sub><br>**taxi** 0.1683<br><sub>A city taxi is often painted yellow with a**[ sign]**</sub><br>**kangaroo** 0.1619 ◦<br><sub>Road signs in Australia**[ warn]**</sub> |
| L21 | **taxi** 0.2901<br><sub>A city taxi is often painted yellow with a**[ sign]**</sub><br>**ostrich** 0.2786 ◦<br><sub>Despite the old**[ saying]**</sub><br>**harmonica** 0.2748<br><sub>An astronaut once carried a harmonica into space and played a short**[ tune]**</sub> | **ostrich** 0.2449 ◦<br><sub>Despite the old**[ saying]**</sub><br>**taxi** 0.2063<br><sub>A city taxi is often painted yellow with a**[ sign]**</sub><br>**harmonica** 0.1937<br><sub>An astronaut once carried a harmonica into space and played a short**[ tune]**</sub> |
| L27 | **ostrich** 0.3479 ◦<br><sub>Despite the old**[ saying]**</sub><br>**trumpet** 0.3353<br><sub>At military ceremonies, a lone trumpet plays the slow evening bugle**[ call]**</sub><br>**taxi** 0.3340<br><sub>A city taxi is often painted yellow with a**[ sign]**</sub> | **ostrich** 0.2307 ◦<br><sub>Despite the old**[ saying]**</sub><br>**taxi** 0.1972<br><sub>A city taxi is often painted yellow with a**[ sign]**</sub><br>**ambulance** 0.1890<br><sub>The word on the front of an ambulance**[ is]**</sub> |

</details>

<details><summary><b>:</b> <sub>token 92 · position 91 · id 25</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.3411<br><sub>As the bow glides across its strings, the violin sings a sweet note**[.]**</sub><br>**saxophone** 0.3389<br><sub>On late-night city streets, a saxophone solo drifts from an open window**[.]**</sub><br>**drum** 0.3303<br><sub>Long ago, the sound of a drum carried news between faraway villages**[.]**</sub> | **kangaroo** 0.1526 ◦<br><sub>Road signs in Australia warn drivers**[ that]**</sub><br>**cello** 0.1435 ◦<br><sub>Many people**[ say]**</sub><br>**ambulance** 0.1304<br><sub>The word on the front of an ambulance**[ is]**</sub> |
| L14 | **kangaroo** 0.2690 ◦<br><sub>Road signs in Australia warn drivers**[ that]**</sub><br>**yo-yo** 0.2544<br><sub>A famous yo-yo trick**[ called]**</sub><br>**owl** 0.2464<br><sub>An owl hoots softly from the treetops to call to its mate**[.]**</sub> | **hippo** 0.1664<br><sub>The name hippo comes from an old word**[ meaning]**</sub><br>**xylophone** 0.1664<br><sub>The name xylophone comes from Greek words**[ meaning]**</sub><br>**yo-yo** 0.1660<br><sub>A famous yo-yo trick**[ called]**</sub> |
| L21 | **yo-yo** 0.2078<br><sub>A famous yo-yo trick**[ called]**</sub><br>**ambulance** 0.2076 ◦<br><sub>When the siren wails**[,]**</sub><br>**ostrich** 0.1971 ◦<br><sub>Despite the old**[ saying]**</sub> | **xylophone** 0.1905<br><sub>The name xylophone comes from Greek words**[ meaning]**</sub><br>**ukulele** 0.1815<br><sub>The name ukulele is often said to**[ mean]**</sub><br>**yo-yo** 0.1644<br><sub>A famous yo-yo trick**[ called]**</sub> |
| L27 | **ostrich** 0.3153 ◦<br><sub>Despite the old**[ saying]**</sub><br>**ostrich** 0.2912 ◦<br><sub>Despite the old saying**[,]**</sub><br>**ukulele** 0.2855<br><sub>The name ukulele is often said to**[ mean]**</sub> | **ostrich** 0.2297 ◦<br><sub>Despite the old saying**[,]**</sub><br>**xylophone** 0.1980<br><sub>The name xylophone comes from Greek words**[ meaning]**</sub><br>**ostrich** 0.1974 ◦<br><sub>Despite the old**[ saying]**</sub> |

</details>

<details><summary><b>"</b> <sub>token 93 · position 92 · id 330</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **kangaroo** 0.3376 ◦<br><sub>Road signs in Australia warn drivers**[ that]**</sub><br>**trampoline** 0.2957 ◦<br><sub>Parents remind kids**[ that]**</sub><br>**ambulance** 0.2772<br><sub>Children learn to call for an ambulance by dialing**[ the]**</sub> | **kangaroo** 0.2042 ◦<br><sub>Road signs in Australia warn drivers**[ that]**</sub><br>**watermelon** 0.1491<br><sub>Tapping a watermelon and hearing a hollow thump tells you**[ it]**</sub><br>**trampoline** 0.1465 ◦<br><sub>Parents remind kids**[ that]**</sub> |
| L14 | **kangaroo** 0.2579 ◦<br><sub>Road signs in Australia warn drivers**[ that]**</sub><br>**trumpet** 0.2403<br><sub>Fanfares on a shiny trumpet announce**[ the]**</sub><br>**kangaroo** 0.2375 ◦<br><sub>Road signs in Australia warn drivers that**[ a]**</sub> | **kangaroo** 0.1610 ◦<br><sub>Road signs in Australia warn drivers**[ that]**</sub><br>**airplane** 0.1270<br><sub>Racing down the runway, the airplane lifts its**[ nose]**</sub><br>**kangaroo** 0.1226 ◦<br><sub>Road signs in Australia warn drivers that**[ a]**</sub> |
| L21 | **ambulance** 0.1647 ◦<br><sub>When the siren wails**[,]**</sub><br>**kangaroo** 0.1602 ◦<br><sub>Road signs in Australia warn drivers**[ that]**</sub><br>**ambulance** 0.1588<br><sub>At the fire station, an ambulance waits ready for the**[ next]**</sub> | **ambulance** 0.1045 ◦<br><sub>Children learn to call**[ for]**</sub><br>**submarine** 0.1026<br><sub>A submarine uses sound waves**[ called]**</sub><br>**ambulance** 0.1022 ◦<br><sub>When the siren wails**[,]**</sub> |
| L27 | **truck** 0.1472 ◦<br><sub>With a loud beep,**[ the]**</sub><br>**ambulance** 0.1433<br><sub>At the fire station, an ambulance waits ready for the**[ next]**</sub><br>**submarine** 0.1330<br><sub>From below the surface, the submarine crew peeks out through a periscope**[.]**</sub> | **truck** 0.1113 ◦<br><sub>With a loud beep,**[ the]**</sub><br>**submarine** 0.0967<br><sub>A submarine uses sound waves**[ called]**</sub><br>**ambulance** 0.0965 ◦<br><sub>When the siren wails**[,]**</sub> |

</details>

<details><summary><b>E</b> <sub>token 94 · position 93 · id 36</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **koala** 0.4885<br><sub>When awake, the koala nibbles**[ e]**</sub><br>**carrot** 0.4869 ◦<br><sub>**[E]**</sub><br>**archery** 0.4413 ◦<br><sub>**[O]**</sub> | **carrot** 0.3614 ◦<br><sub>**[E]**</sub><br>**koala** 0.2822<br><sub>When awake, the koala nibbles**[ e]**</sub><br>**archery** 0.2063 ◦<br><sub>**[O]**</sub> |
| L14 | **koala** 0.4645<br><sub>When awake, the koala nibbles**[ e]**</sub><br>**tennis** 0.4063<br><sub>Scoring in tennis uses odd words like love,**[ de]**</sub><br>**owl** 0.4057 ◦<br><sub>Campers listen quietly for the**[ h]**</sub> | **carrot** 0.3379 ◦<br><sub>**[E]**</sub><br>**koala** 0.3031<br><sub>When awake, the koala nibbles**[ e]**</sub><br>**koala** 0.2176 ◦<br><sub>Tall**[ e]**</sub> |
| L21 | **koala** 0.4527<br><sub>When awake, the koala nibbles**[ e]**</sub><br>**koala** 0.4205 ◦<br><sub>Tall**[ e]**</sub><br>**carrot** 0.4136 ◦<br><sub>**[E]**</sub> | **carrot** 0.4617 ◦<br><sub>**[E]**</sub><br>**koala** 0.3975<br><sub>When awake, the koala nibbles**[ e]**</sub><br>**koala** 0.3649 ◦<br><sub>Tall**[ e]**</sub> |
| L27 | **carrot** 0.4054 ◦<br><sub>**[E]**</sub><br>**koala** 0.3006<br><sub>When awake, the koala nibbles**[ e]**</sub><br>**koala** 0.2934 ◦<br><sub>Tall**[ e]**</sub> | **carrot** 0.4817 ◦<br><sub>**[E]**</sub><br>**koala** 0.3102 ◦<br><sub>Tall**[ e]**</sub><br>**koala** 0.2845<br><sub>When awake, the koala nibbles**[ e]**</sub> |

</details>

<details><summary><b>ch</b> <sub>token 95 · position 94 · id 331</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **swan** 0.3422<br><sub>A baby swan is called a**[ cy]**</sub><br>**grape** 0.3394 ◦<br><sub>S**[que]**</sub><br>**lemon** 0.3394 ◦<br><sub>S**[que]**</sub> | **submarine** 0.1377<br><sub>A submarine uses sound waves called son**[ar]**</sub><br>**submarine** 0.1327<br><sub>A submarine uses sound waves called**[ son]**</sub><br>**swan** 0.1277<br><sub>A baby swan is called a**[ cy]**</sub> |
| L14 | **lemon** 0.4124 ◦<br><sub>S**[que]**</sub><br>**grape** 0.4124 ◦<br><sub>S**[que]**</sub><br>**bicycle** 0.4124 ◦<br><sub>S**[que]**</sub> | **lemon** 0.2110 ◦<br><sub>S**[que]**</sub><br>**grape** 0.2110 ◦<br><sub>S**[que]**</sub><br>**bicycle** 0.2110 ◦<br><sub>S**[que]**</sub> |
| L21 | **apple** 0.2226 ◦<br><sub>In autumn**[ orch]**</sub><br>**koala** 0.2215<br><sub>When awake, the koala nibbles e**[uc]**</sub><br>**onion** 0.2208 ◦<br><sub>Garlic,**[ ch]**</sub> | **onion** 0.1849 ◦<br><sub>**[Ch]**</sub><br>**gymnastics** 0.1849 ◦<br><sub>**[Ch]**</sub><br>**onion** 0.1754 ◦<br><sub>Garlic,**[ ch]**</sub> |
| L27 | **apple** 0.2043 ◦<br><sub>In autumn**[ orch]**</sub><br>**cherry** 0.1971<br><sub>Along quiet country lanes, a cherry**[ orch]**</sub><br>**onion** 0.1922 ◦<br><sub>Garlic,**[ ch]**</sub> | **gymnastics** 0.1341 ◦<br><sub>**[Ch]**</sub><br>**onion** 0.1341 ◦<br><sub>**[Ch]**</sub><br>**onion** 0.1198 ◦<br><sub>Garlic,**[ ch]**</sub> |

</details>

<details><summary><b>elon</b> <sub>token 96 · position 95 · id 65467</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **monkey** 0.3068 ◦<br><sub>Nim**[ble]**</sub><br>**badminton** 0.3038 ●<br><sub>Gym classes often teach badm**[inton]**</sub><br>**tambourine** 0.3004<br><sub>The jingles on a tambourine are called z**[ils]**</sub> | **monkey** 0.1359 ◦<br><sub>Nim**[ble]**</sub><br>**robot** 0.1112<br><sub>A playwright first used the word robot in a story about**[ machine]**</sub><br>**tambourine** 0.1101<br><sub>The jingles on a tambourine are called z**[ils]**</sub> |
| L14 | **ambulance** 0.2739 ◦<br><sub>When the s**[iren]**</sub><br>**badminton** 0.2701 ●<br><sub>Light rackets with thin strings are used to hit the badm**[inton]**</sub><br>**badminton** 0.2685 ●<br><sub>Feathers make the badm**[inton]**</sub> | **badminton** 0.1337 ●<br><sub>Light rackets with thin strings are used to hit the badm**[inton]**</sub><br>**swimming** 0.1325<br><sub>Turning the head to breathe is a key part of swimming fre**[estyle]**</sub><br>**marbles** 0.1253<br><sub>Friends trade marbles at recess, swapping cat's-**[eyes]**</sub> |
| L21 | **rocket** 0.2072<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub><br>**ambulance** 0.2044 ◦<br><sub>When the s**[iren]**</sub><br>**eagle** 0.1996 ●<br><sub>Diving fast, the**[ eagle]**</sub> | **tractor** 0.1151<br><sub>On the farm, the tractor waits in a red barn until planting**[ season]**</sub><br>**rocket** 0.1127<br><sub>Parts of the rocket fall away once their**[ fuel]**</sub><br>**rocket** 0.1043<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub> |
| L27 | **rocket** 0.1998<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub><br>**helicopter** 0.1840<br><sub>A helicopter can land in tiny spaces where no**[ runway]**</sub><br>**pineapple** 0.1836 ◦<br><sub>Once its tough skin**[ is]**</sub> | **rocket** 0.1154<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub><br>**pineapple** 0.1114 ◦<br><sub>Once its tough skin**[ is]**</sub><br>**helicopter** 0.1035<br><sub>A helicopter can land in tiny spaces where no**[ runway]**</sub> |

</details>

<details><summary><b>compromised</b> <sub>token 97 · position 96 · id 44500</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **balloon** 0.2503<br><sub>A helium balloon slowly shrinks because the tiny gas bits**[ leak]**</sub><br>**zebra** 0.2477 ◦<br><sub>When it senses**[ trouble]**</sub><br>**hockey** 0.2418<br><sub>Fans bang on the glass when their hockey team**[ scores]**</sub> | **chair** 0.1283<br><sub>Kings once sat on a fancy chair called a throne**[ decorated]**</sub><br>**van** 0.1174<br><sub>Kids race outside when they hear the music of the van**[ coming]**</sub><br>**balloon** 0.1171<br><sub>A helium balloon slowly shrinks because the tiny gas bits**[ leak]**</sub> |
| L14 | **zebra** 0.2909 ◦<br><sub>When it senses**[ trouble]**</sub><br>**soccer** 0.2583<br><sub>In giant stadiums, crowds of fans cheer as soccer teams battle for the**[ cup]**</sub><br>**checkers** 0.2560<br><sub>A computer program solved checkers**[ completely]**</sub> | **zebra** 0.1342 ◦<br><sub>When it senses**[ trouble]**</sub><br>**kangaroo** 0.1134<br><sub>Road signs in Australia warn drivers that a kangaroo may cross**[ ahead]**</sub><br>**checkers** 0.1127<br><sub>A computer program solved checkers**[ completely]**</sub> |
| L21 | **zebra** 0.2808 ◦<br><sub>When it senses**[ trouble]**</sub><br>**chess** 0.2718 ◦<br><sub>Trapping the king so it cannot**[ escape]**</sub><br>**rocket** 0.2683<br><sub>Parts of the rocket fall away once their fuel is used**[ up]**</sub> | **zebra** 0.1323 ◦<br><sub>When it senses**[ trouble]**</sub><br>**chess** 0.1043 ◦<br><sub>Trapping the king so it cannot**[ escape]**</sub><br>**pinwheel** 0.1016<br><sub>Toddlers squeal with delight as the pinwheel spins faster in the wind**[.]**</sub> |
| L27 | **elephant** 0.2975<br><sub>People say an elephant never forget**[s]**</sub><br>**cherry** 0.2891<br><sub>Every spring, crowds gather in parks to admire cherry blossoms in full**[ bloom]**</sub><br>**chess** 0.2840<br><sub>At big tournaments, chess players sit silently with a ticking clock beside**[ them]**</sub> | **zebra** 0.1301 ◦<br><sub>When it senses**[ trouble]**</sub><br>**broccoli** 0.1300<br><sub>At the farmers market, fresh broccoli is piled high in green**[ crates]**</sub><br>**table** 0.1228<br><sub>Kids help set the table with plates,**[ cups]**</sub> |

</details>

<details><summary><b>,</b> <sub>token 98 · position 97 · id 11</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **karate** 0.3558 ◦<br><sub>Strong kicks**[,]**</sub><br>**ambulance** 0.3424 ◦<br><sub>When the siren wails**[,]**</sub><br>**motorcycle** 0.3331 ◦<br><sub>In heavy traffic**[,]**</sub> | **broccoli** 0.1524 ◦<br><sub>Left too long**[,]**</sub><br>**onion** 0.1473<br><sub>Cooked slowly in butter, an onion turns golden**[,]**</sub><br>**banana** 0.1441<br><sub>Peeling a banana is easy**[,]**</sub> |
| L14 | **ambulance** 0.2957 ◦<br><sub>When the siren wails**[,]**</sub><br>**lion** 0.2560 ◦<br><sub>When it roars**[,]**</sub><br>**owl** 0.2473 ◦<br><sub>Deep in the forest**[,]**</sub> | **ambulance** 0.1501 ◦<br><sub>When the siren wails**[,]**</sub><br>**kangaroo** 0.1297 ◦<br><sub>Road signs in Australia warn drivers that**[ a]**</sub><br>**lion** 0.1279 ◦<br><sub>When it roars**[,]**</sub> |
| L21 | **ambulance** 0.2840 ◦<br><sub>When the siren wails**[,]**</sub><br>**eagle** 0.2179 ◦<br><sub>Diving fast**[,]**</sub><br>**rocket** 0.2066<br><sub>With a mighty roar, the rocket blasts off**[ and]**</sub> | **ambulance** 0.2213 ◦<br><sub>When the siren wails**[,]**</sub><br>**lion** 0.1296 ◦<br><sub>When it roars**[,]**</sub><br>**eagle** 0.1252 ◦<br><sub>Diving fast**[,]**</sub> |
| L27 | **ambulance** 0.2450 ◦<br><sub>When the siren wails**[,]**</sub><br>**taxi** 0.2084<br><sub>On busy downtown streets, a taxi weaves through traffic**[ to]**</sub><br>**train** 0.1961 ◦<br><sub>Before leaving the station**[,]**</sub> | **ambulance** 0.1845 ◦<br><sub>When the siren wails**[,]**</sub><br>**taxi** 0.0999<br><sub>On busy downtown streets, a taxi weaves through traffic**[ to]**</sub><br>**ambulance** 0.0953 ◦<br><sub>Outside the**[ emergency]**</sub> |

</details>

<details><summary><b>extraction</b> <sub>token 99 · position 98 · id 33289</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **helicopter** 0.3383 ◦<br><sub>A**[ rescue]**</sub><br>**helicopter** 0.3274 ●<br><sub>On the roof of the hospital, a**[ helicopter]**</sub><br>**ambulance** 0.3234 ●<br><sub>On remote islands, a flying**[ ambulance]**</sub> | **helicopter** 0.1915<br><sub>A rescue helicopter lowers a rope to lift people**[ out]**</sub><br>**taxi** 0.1709<br><sub>When someone waves from the curb, the taxi pulls over to pick them**[ up]**</sub><br>**taxi** 0.1511<br><sub>When someone waves from the curb, the taxi pulls over to**[ pick]**</sub> |
| L14 | **helicopter** 0.3214 ◦<br><sub>A**[ rescue]**</sub><br>**truck** 0.3145<br><sub>With a loud beep, the truck backs up slowly into the**[ loading]**</sub><br>**van** 0.3107 ◦<br><sub>On narrow neighborhood streets, a**[ delivery]**</sub> | **truck** 0.1694<br><sub>With a loud beep, the truck backs up slowly into the**[ loading]**</sub><br>**helicopter** 0.1581 ◦<br><sub>A**[ rescue]**</sub><br>**table** 0.1333 ◦<br><sub>**[Extra]**</sub> |
| L21 | **helicopter** 0.2924 ◦<br><sub>A**[ rescue]**</sub><br>**rocket** 0.2777<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub><br>**truck** 0.2575<br><sub>With a loud beep, the truck backs up slowly into the**[ loading]**</sub> | **helicopter** 0.2103 ◦<br><sub>A**[ rescue]**</sub><br>**rocket** 0.1807<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub><br>**penguin** 0.1632<br><sub>Children giggle as the penguin hops from rock to rock at**[ feeding]**</sub> |
| L27 | **helicopter** 0.2600 ◦<br><sub>A**[ rescue]**</sub><br>**rocket** 0.2447<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub><br>**helicopter** 0.2164<br><sub>On the roof of the hospital, a helicopter lands on a painted**[ landing]**</sub> | **helicopter** 0.2167 ◦<br><sub>A**[ rescue]**</sub><br>**rocket** 0.1940<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub><br>**helicopter** 0.1513<br><sub>On the roof of the hospital, a helicopter lands on a painted**[ landing]**</sub> |

</details>

<details><summary><b>point</b> <sub>token 100 · position 99 · id 1486</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **helicopter** 0.3390<br><sub>On the roof of the hospital, a helicopter lands on a painted landing**[ pad]**</sub><br>**rocket** 0.3267 ◦<br><sub>At the launch**[ pad]**</sub><br>**archery** 0.3036 ◦<br><sub>Out on grassy fields behind safety**[ lines]**</sub> | **helicopter** 0.1678<br><sub>On the roof of the hospital, a helicopter lands on a painted landing**[ pad]**</sub><br>**rocket** 0.1480 ◦<br><sub>At the launch**[ pad]**</sub><br>**penguin** 0.1461<br><sub>Children giggle as the penguin hops from rock to rock at feeding**[ time]**</sub> |
| L14 | **rocket** 0.3215 ◦<br><sub>At the launch**[ pad]**</sub><br>**truck** 0.2881<br><sub>With a loud beep, the truck backs up slowly into the loading**[ dock]**</sub><br>**puzzle** 0.2748<br><sub>Friends cheer when the last puzzle**[ piece]**</sub> | **rocket** 0.1609 ◦<br><sub>At the launch**[ pad]**</sub><br>**helicopter** 0.1319<br><sub>A helicopter can land in tiny spaces where no**[ runway]**</sub><br>**surfing** 0.1197<br><sub>A leash tied to the ankle keeps the surfing**[ board]**</sub> |
| L21 | **rocket** 0.2623 ◦<br><sub>At the launch**[ pad]**</sub><br>**archery** 0.2233 ◦<br><sub>Out on grassy fields behind safety**[ lines]**</sub><br>**truck** 0.2197<br><sub>With a loud beep, the truck backs up slowly into the loading**[ dock]**</sub> | **rocket** 0.1313 ◦<br><sub>At the launch**[ pad]**</sub><br>**archery** 0.1217<br><sub>Olympic archery**[ targets]**</sub><br>**parrot** 0.1157 ◦<br><sub>Two toes**[ point]**</sub> |
| L27 | **rocket** 0.2206 ◦<br><sub>At the launch**[ pad]**</sub><br>**submarine** 0.1905 ◦<br><sub>At the naval**[ base]**</sub><br>**rocket** 0.1894<br><sub>Parts of the rocket fall away once their fuel**[ is]**</sub> | **rocket** 0.1348 ◦<br><sub>At the launch**[ pad]**</sub><br>**archery** 0.1097<br><sub>Olympic archery**[ targets]**</sub><br>**helicopter** 0.1095<br><sub>A helicopter can land**[ in]**</sub> |

</details>

<details><summary><b>compromised</b> <sub>token 101 · position 100 · id 44500</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **bowling** 0.2224<br><sub>Special shoes with smooth soles are worn so bowling lanes stay**[ polished]**</sub><br>**seesaw** 0.2200<br><sub>When one rider pushes up, the seesaw tips and**[ the]**</sub><br>**van** 0.2156<br><sub>Kids race outside when they hear the music of the van coming**[ closer]**</sub> | **parrot** 0.1634 ◦<br><sub>Two toes point forward and two**[ point]**</sub><br>**parrot** 0.1484 ◦<br><sub>Two toes point forward and**[ two]**</sub><br>**harmonica** 0.1381<br><sub>Each hole of a harmonica plays one note when blown and another**[ when]**</sub> |
| L14 | **kangaroo** 0.1928<br><sub>Road signs in Australia warn drivers that a kangaroo may cross**[ ahead]**</sub><br>**sandcastle** 0.1897<br><sub>The rising tide slowly washes the sandcastle**[ away]**</sub><br>**helicopter** 0.1849<br><sub>A helicopter can land in tiny spaces where no runway would**[ fit]**</sub> | **swimming** 0.1230 ◦<br><sub>Breaststroke, back**[stroke]**</sub><br>**trumpet** 0.1065<br><sub>Three piston valves on the trumpet are pressed down by**[ three]**</sub><br>**kangaroo** 0.0996<br><sub>Road signs in Australia warn drivers that a kangaroo may cross**[ ahead]**</sub> |
| L21 | **rocket** 0.3689<br><sub>Parts of the rocket fall away once their fuel is used**[ up]**</sub><br>**elephant** 0.3600<br><sub>People say an elephant never forget**[s]**</sub><br>**tambourine** 0.3543<br><sub>Shaking the tambourine makes the little cymbals jingle all at**[ once]**</sub> | **monkey** 0.1323 ◦<br><sub>Nimble hands and a curious**[ face]**</sub><br>**elephant** 0.1308<br><sub>People say an elephant never forget**[s]**</sub><br>**zebra** 0.1155 ◦<br><sub>When it senses**[ trouble]**</sub> |
| L27 | **elephant** 0.4028<br><sub>People say an elephant never forget**[s]**</sub><br>**gorilla** 0.3836 ◦<br><sub>Deep in the misty mountain forests of central**[ Africa]**</sub><br>**kangaroo** 0.3768<br><sub>Road signs in Australia warn drivers that a kangaroo may cross**[ ahead]**</sub> | **gorilla** 0.1326 ◦<br><sub>Deep in the misty mountain forests of central**[ Africa]**</sub><br>**elephant** 0.1285<br><sub>People say an elephant never forget**[s]**</sub><br>**table** 0.1263<br><sub>Kids help set the table with plates,**[ cups]**</sub> |

</details>

<details><summary><b>,</b> <sub>token 102 · position 101 · id 11</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **swimming** 0.4189 ◦<br><sub>Breaststroke, backstroke**[,]**</sub><br>**ambulance** 0.3976<br><sub>Inside every ambulance are bandages, oxygen tanks**[,]**</sub><br>**karate** 0.3773 ◦<br><sub>Strong kicks, quick blocks**[,]**</sub> | **swimming** 0.2653 ◦<br><sub>Breaststroke, backstroke**[,]**</sub><br>**onion** 0.2075<br><sub>Cooked slowly in butter, an onion turns golden**[,]**</sub><br>**swimming** 0.2042 ◦<br><sub>Breaststroke, backstroke, butterfly**[,]**</sub> |
| L14 | **karate** 0.2138 ◦<br><sub>Strong kicks, quick blocks**[,]**</sub><br>**ambulance** 0.2100 ◦<br><sub>When the siren wails**[,]**</sub><br>**seesaw** 0.2034<br><sub>When one rider pushes up, the seesaw tips and**[ the]**</sub> | **hockey** 0.1353<br><sub>Instead of a ball, ice hockey uses a hard, flat**[,]**</sub><br>**karate** 0.1291 ◦<br><sub>Strong kicks, quick blocks**[,]**</sub><br>**kangaroo** 0.1283 ◦<br><sub>Road signs in Australia warn drivers that**[ a]**</sub> |
| L21 | **ambulance** 0.2782 ◦<br><sub>When the siren wails**[,]**</sub><br>**eagle** 0.2101 ◦<br><sub>Diving fast**[,]**</sub><br>**lion** 0.2035 ◦<br><sub>When it roars**[,]**</sub> | **ambulance** 0.2274 ◦<br><sub>When the siren wails**[,]**</sub><br>**lion** 0.1459 ◦<br><sub>When it roars**[,]**</sub><br>**eagle** 0.1341 ◦<br><sub>Diving fast**[,]**</sub> |
| L27 | **ambulance** 0.2522 ◦<br><sub>When the siren wails**[,]**</sub><br>**taxi** 0.2187<br><sub>On busy downtown streets, a taxi weaves through traffic**[ to]**</sub><br>**sofa** 0.2023<br><sub>Kids bounce on the sofa until a grown-up asks them**[ to]**</sub> | **ambulance** 0.1850 ◦<br><sub>When the siren wails**[,]**</sub><br>**sofa** 0.1151<br><sub>Kids bounce on the sofa until a grown-up asks them**[ to]**</sub><br>**taxi** 0.1057<br><sub>On busy downtown streets, a taxi weaves through traffic**[ to]**</sub> |

</details>

<details><summary><b>I</b> <sub>token 103 · position 102 · id 358</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **flute** 0.3233 ◦<br><sub>On quiet mountain hillsides,**[ she]**</sub><br>**ambulance** 0.2839<br><sub>Inside every ambulance are bandages, oxygen tanks, and**[ a]**</sub><br>**tiger** 0.2835<br><sub>The large paws of a tiger hide sharp claws that**[ it]**</sub> | **checkers** 0.1736 ◦<br><sub>Little brothers shout king**[ me]**</sub><br>**marbles** 0.1676<br><sub>Grandpa teaches the kids to shoot marbles the way**[ he]**</sub><br>**flute** 0.1632 ◦<br><sub>On quiet mountain hillsides,**[ she]**</sub> |
| L14 | **flute** 0.2348 ◦<br><sub>On quiet mountain hillsides,**[ she]**</sub><br>**skating** 0.2319 ◦<br><sub>First-time skaters cling to the wall while**[ they]**</sub><br>**koala** 0.2254<br><sub>Sharp curved claws help the koala grip tree trunks as**[ it]**</sub> | **flute** 0.1550 ◦<br><sub>On quiet mountain hillsides,**[ she]**</sub><br>**shelf** 0.1314<br><sub>A floating shelf hides its supports inside the wall, so**[ it]**</sub><br>**skating** 0.1295 ◦<br><sub>First-time skaters cling to the wall while**[ they]**</sub> |
| L21 | **watermelon** 0.2408<br><sub>Tapping a watermelon and hearing a hollow thump tells you**[ it]**</sub><br>**taxi** 0.2259<br><sub>The light on top of a taxi turns on when**[ it]**</sub><br>**chess** 0.2159 ◦<br><sub>Trapping the king so**[ it]**</sub> | **watermelon** 0.1607<br><sub>Tapping a watermelon and hearing a hollow thump tells you**[ it]**</sub><br>**taxi** 0.1133<br><sub>The light on top of a taxi turns on when**[ it]**</sub><br>**taxi** 0.1076<br><sub>On busy downtown streets, a taxi**[ we]**</sub> |
| L27 | **van** 0.2826 ◦<br><sub>Kids race outside when**[ they]**</sub><br>**skating** 0.2790 ◦<br><sub>Friends hold hands and laugh when**[ they]**</sub><br>**doll** 0.2763<br><sub>Some kinds of doll have eyes that close when**[ they]**</sub> | **doll** 0.1017<br><sub>Some kinds of doll have eyes that close when**[ they]**</sub><br>**strawberry** 0.1009<br><sub>At pick-your-own farms, visitors fill baskets with every ripe strawberry**[ they]**</sub><br>**kangaroo** 0.1008<br><sub>Road signs in Australia warn drivers that a kangaroo**[ may]**</sub> |

</details>

<details><summary><b>'m</b> <sub>token 104 · position 103 · id 2846</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **bed** 0.3280<br><sub>Young kids love jumping on the bed even though they**[ are]**</sub><br>**violin** 0.2851<br><sub>Some old violin makers in Italy built instruments that**[ are]**</sub><br>**watermelon** 0.2794<br><sub>Tapping a watermelon and hearing a hollow thump tells you it**[ is]**</sub> | **bed** 0.1960<br><sub>Young kids love jumping on the bed even though they**[ are]**</sub><br>**broccoli** 0.1577<br><sub>Some kids call broccoli little trees and pretend to**[ be]**</sub><br>**watermelon** 0.1549<br><sub>Tapping a watermelon and hearing a hollow thump tells you it**[ is]**</sub> |
| L14 | **taxi** 0.2572<br><sub>The light on top of a taxi turns on when it**[ is]**</sub><br>**watermelon** 0.2429<br><sub>Tapping a watermelon and hearing a hollow thump tells you it**[ is]**</sub><br>**kite** 0.2406<br><sub>A long tail of ribbons trails behind the kite to keep**[ it]**</sub> | **airplane** 0.1548<br><sub>Racing down the runway, the airplane lifts its nose**[ and]**</sub><br>**gorilla** 0.1541 ◦<br><sub>People**[ are]**</sub><br>**sofa** 0.1298<br><sub>On lazy afternoons, the sofa**[ is]**</sub> |
| L21 | **taxi** 0.2218<br><sub>The light on top of a taxi turns on when it**[ is]**</sub><br>**helicopter** 0.2004<br><sub>A small rotor on the tail keeps the helicopter**[ from]**</sub><br>**airplane** 0.1996<br><sub>At the airport, an airplane waits at the gate while bags**[ are]**</sub> | **bed** 0.1389<br><sub>Young kids love jumping on the bed even though they**[ are]**</sub><br>**eagle** 0.1336 ◦<br><sub>Diving fast**[,]**</sub><br>**zebra** 0.1124<br><sub>When it senses trouble, a zebra kicks hard and**[ runs]**</sub> |
| L27 | **taxi** 0.2187<br><sub>The light on top of a taxi turns on when it**[ is]**</sub><br>**checkers** 0.2160<br><sub>Reaching the far side lets a checkers piece**[ become]**</sub><br>**zebra** 0.2129<br><sub>A baby zebra can stand up and walk within an hour**[ of]**</sub> | **checkers** 0.1010<br><sub>Reaching the far side lets a checkers piece**[ become]**</sub><br>**sofa** 0.0976<br><sub>On lazy afternoons, the sofa**[ is]**</sub><br>**helicopter** 0.0930<br><sub>A rescue helicopter lowers**[ a]**</sub> |

</details>

<details><summary><b>being</b> <sub>token 105 · position 104 · id 1694</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **zebra** 0.3499<br><sub>A baby zebra can stand up and walk within an hour of**[ being]**</sub><br>**grape** 0.2997<br><sub>A raisin is simply a grape that has**[ been]**</sub><br>**airplane** 0.2890<br><sub>At the airport, an airplane waits at the gate while bags**[ are]**</sub> | **zebra** 0.2503<br><sub>A baby zebra can stand up and walk within an hour of**[ being]**</sub><br>**grape** 0.1981<br><sub>A raisin is simply a grape that has**[ been]**</sub><br>**potato** 0.1617<br><sub>In Ireland and Peru, the potato has**[ been]**</sub> |
| L14 | **zebra** 0.2670<br><sub>A baby zebra can stand up and walk within an hour of**[ being]**</sub><br>**airplane** 0.2285<br><sub>At the airport, an airplane waits at the gate while bags**[ are]**</sub><br>**taxi** 0.2256<br><sub>The light on top of a taxi turns on when it**[ is]**</sub> | **zebra** 0.1680<br><sub>A baby zebra can stand up and walk within an hour of**[ being]**</sub><br>**scooter** 0.1328<br><sub>A folding scooter can**[ be]**</sub><br>**marbles** 0.1315<br><sub>Rare antique marbles can**[ be]**</sub> |
| L21 | **zebra** 0.2458<br><sub>A baby zebra can stand up and walk within an hour of**[ being]**</sub><br>**lion** 0.2388<br><sub>When it roars, a lion can**[ be]**</sub><br>**van** 0.2339<br><sub>In the school parking lot, a van waits**[ to]**</sub> | **lion** 0.1435<br><sub>When it roars, a lion can**[ be]**</sub><br>**zebra** 0.1286<br><sub>A baby zebra can stand up and walk within an hour of**[ being]**</sub><br>**archery** 0.1153 ◦<br><sub>In old legends, heroes in the forest**[ are]**</sub> |
| L27 | **zebra** 0.2604<br><sub>A baby zebra can stand up and walk within an hour of**[ being]**</sub><br>**doll** 0.2559<br><sub>A doll has a little face, soft hair, and clothes that can**[ be]**</sub><br>**rocket** 0.2445<br><sub>Parts of the rocket fall away once their fuel**[ is]**</sub> | **grape** 0.1409<br><sub>Squeezing a grape releases sweet juice that can**[ be]**</sub><br>**doll** 0.1311<br><sub>A doll has a little face, soft hair, and clothes that can**[ be]**</sub><br>**lion** 0.1289<br><sub>When it roars, a lion can**[ be]**</sub> |

</details>

<details><summary><b>pursued</b> <sub>token 106 · position 105 · id 46531</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **badminton** 0.3922 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**balloon** 0.3800 ◦<br><sub>Little ones giggle and**[ chase]**</sub><br>**soccer** 0.3501 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub> | **badminton** 0.2765 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**balloon** 0.2712 ◦<br><sub>Little ones giggle and**[ chase]**</sub><br>**soccer** 0.2559 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub> |
| L14 | **balloon** 0.2661 ◦<br><sub>Little ones giggle and**[ chase]**</sub><br>**badminton** 0.2531 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**zebra** 0.2395<br><sub>When it senses trouble, a zebra kicks hard and**[ runs]**</sub> | **balloon** 0.1698 ◦<br><sub>Little ones giggle and**[ chase]**</sub><br>**soccer** 0.1467 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**badminton** 0.1351 ◦<br><sub>Cousins laugh while**[ chasing]**</sub> |
| L21 | **swan** 0.2881<br><sub>In a famous ballet, every swan is**[ played]**</sub><br>**ambulance** 0.2852<br><sub>When the siren wails, cars pull aside so the ambulance can**[ pass]**</sub><br>**chess** 0.2835 ◦<br><sub>Trapping the king so it cannot**[ escape]**</sub> | **swan** 0.1750<br><sub>In a famous ballet, every swan is**[ played]**</sub><br>**trampoline** 0.1566<br><sub>The first trampoline was**[ inspired]**</sub><br>**soccer** 0.1352 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub> |
| L27 | **swan** 0.2883<br><sub>In a famous ballet, every swan is**[ played]**</sub><br>**accordion** 0.2860<br><sub>The accordion is sometimes nicknamed the squeezebox because of how it is**[ played]**</sub><br>**taxi** 0.2744<br><sub>When someone waves from the curb, the taxi pulls over to pick them**[ up]**</sub> | **swan** 0.1547<br><sub>In a famous ballet, every swan is**[ played]**</sub><br>**trampoline** 0.1210<br><sub>The first trampoline was**[ inspired]**</sub><br>**accordion** 0.1197<br><sub>The accordion is sometimes nicknamed the squeezebox because of how it is**[ played]**</sub> |

</details>

<details><summary><b>."</b> <sub>token 107 · position 106 · id 1210</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **owl** 0.4180<br><sub>An owl hoots softly from the treetops to call to its mate**[.]**</sub><br>**kangaroo** 0.4178<br><sub>Road signs in Australia warn drivers that a kangaroo may cross ahead**[.]**</sub><br>**marbles** 0.4160<br><sub>Friends trade marbles at recess, swapping cat's-eyes for shiny steelies**[.]**</sub> | **marbles** 0.1312<br><sub>Friends trade marbles at recess, swapping cat's-eyes for shiny steelies**[.]**</sub><br>**ambulance** 0.1076<br><sub>Inside every ambulance are bandages, oxygen tanks, and a stretcher on wheels**[.]**</sub><br>**rhino** 0.1073<br><sub>Keepers gently scratch the rhino behind its ears, and it loves the attention**[.]**</sub> |
| L14 | **owl** 0.3328<br><sub>An owl hoots softly from the treetops to call to its mate**[.]**</sub><br>**helicopter** 0.3252<br><sub>A rescue helicopter lowers a rope to lift people out of danger**[.]**</sub><br>**eagle** 0.3155<br><sub>Bird watchers use binoculars to follow an eagle circling over the valley**[.]**</sub> | **helicopter** 0.1174<br><sub>A rescue helicopter lowers a rope to lift people out of danger**[.]**</sub><br>**yo-yo** 0.1092<br><sub>Dad dusts off his old yo-yo and shows everyone a trick from his childhood**[.]**</sub><br>**airplane** 0.1092<br><sub>Racing down the runway, the airplane lifts its nose**[ and]**</sub> |
| L21 | **eagle** 0.4079<br><sub>Bird watchers use binoculars to follow an eagle circling over the valley**[.]**</sub><br>**van** 0.3963<br><sub>Movers pack a big van with couches and boxes for a new home**[.]**</sub><br>**hockey** 0.3956<br><sub>A goalie in thick pads blocks shots in front of the hockey net**[.]**</sub> | **seesaw** 0.1548<br><sub>Kids sing a rhyme as they bounce up and down on the seesaw together**[.]**</sub><br>**van** 0.1548<br><sub>Movers pack a big van with couches and boxes for a new home**[.]**</sub><br>**helicopter** 0.1513<br><sub>A rescue helicopter lowers a rope to lift people out of danger**[.]**</sub> |
| L27 | **owl** 0.3053<br><sub>An owl hoots softly from the treetops to call to its mate**[.]**</sub><br>**monkey** 0.3012<br><sub>A howler monkey can be heard calling from miles away in the forest**[.]**</sub><br>**cherry** 0.2995<br><sub>Every spring, crowds gather in parks to admire cherry blossoms in full**[ bloom]**</sub> | **hippo** 0.0956<br><sub>Kids clap when the hippo yawns and shows its big teeth to the crowd**[.]**</sub><br>**checkers** 0.0918<br><sub>Little brothers shout king me whenever a checkers piece reaches the far row**[.]**</sub><br>**tennis** 0.0885<br><sub>A tennis ball is fuzzy, bright yellow-green, and very b**[ouncy]**</sub> |

</details>


Back to [`RECREATION.md`](RECREATION.md).
