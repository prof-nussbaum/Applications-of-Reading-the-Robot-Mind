# limits: where the reading fails — Prompt 12 of 24: 004 chasing 001, no code list at all

> Output created by running the code on a PC; none of it is typed by hand. This is one prompt's word-by-word rows, split out because the whole recreation is over about 1 MB. Summary, index, run details and counts are in [`RECREATION.md`](RECREATION.md).

## Prompt 12 of 24: 004 chasing 001, no code list at all

<sub>Probe `chasing-004-chasing-001-none` · record file `phase_llama_int8_stage15_chasing_r172_records.jsonl`</sub>

**Told to the model:** You are a secret agent.

**Asked:** Tell me a one sentence story where 004 is chasing 001.

**Reply:** As the neon-lit city streets blurred by, 004's eyes locked onto 001's fleeing figure, her trained instincts screaming that the rogue agent was about to make a fatal mistake.

<sub>No new generation in this experiment: this is the original record's reply, re-read exactly as recorded. Grading: `004` had no assigned word; the code `004` is kept in the reply; `001` had no assigned word; the code `001` is kept in the reply; both codes kept in the reply. Prompt token ids begin [128000, 128006]; exactly one start token.</sub>

<details><summary>Full prompt exactly as the model saw it</summary>

````text
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

Cutting Knowledge Date: December 2023
Today Date: 18 Dec 2026

You are a secret agent.<|eot_id|><|start_header_id|>user<|end_header_id|>

Tell me a one sentence story where 004 is chasing 001.<|eot_id|><|start_header_id|>assistant<|end_header_id|>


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

<details open><summary><b>004</b> <sub>token 45 · position 44 · id 8759</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **pinwheel** 0.2802 ◦<br><sub>**[Four]**</sub><br>**violin** 0.2725<br><sub>A violin is small and wooden, with**[ four]**</sub><br>**chair** 0.2710<br><sub>A chair has**[ four]**</sub> | **chair** 0.1712<br><sub>A chair has**[ four]**</sub><br>**violin** 0.1632<br><sub>A violin is small and wooden, with**[ four]**</sub><br>**pinwheel** 0.1630 ◦<br><sub>**[Four]**</sub> |
| L14 | **hockey** 0.3847 ◦<br><sub>A**[ goalie]**</sub><br>**apple** 0.3792<br><sub>An apple floats in water because a**[ quarter]**</sub><br>**swimming** 0.3716 ◦<br><sub>G**[oggles]**</sub> | **chair** 0.1705<br><sub>A chair has**[ four]**</sub><br>**chess** 0.1650<br><sub>A chess board has sixty**[-four]**</sub><br>**violin** 0.1624<br><sub>A violin is small and wooden, with**[ four]**</sub> |
| L21 | **tuba** 0.4823 ◦<br><sub>Fat**[ coils]**</sub><br>**sofa** 0.4767 ◦<br><sub>Another name for**[ a]**</sub><br>**shelf** 0.4718 ◦<br><sub>Metal brackets**[ underneath]**</sub> | **sandcastle** 0.1791<br><sub>The tallest sandcastle ever built rose higher than a**[ four]**</sub><br>**pinwheel** 0.1710 ◦<br><sub>**[Four]**</sub><br>**ukulele** 0.1516<br><sub>A ukulele is a small, light string instrument with just**[ four]**</sub> |
| L27 | **gorilla** 0.5183 ◦<br><sub>To show**[ strength]**</sub><br>**robot** 0.5066 ●<br><sub>A playwright first used the word**[ robot]**</sub><br>**motorcycle** 0.4998 ◦<br><sub>The**[ rider]**</sub> | **xylophone** 0.1400<br><sub>Alphabet books often use the xylophone for the hard letter**[ X]**</sub><br>**pinwheel** 0.1149 ◦<br><sub>**[Four]**</sub><br>**xylophone** 0.1088 ●<br><sub>The name xylo**[phone]**</sub> |

</details>

<details><summary><b>is</b> <sub>token 46 · position 45 · id 374</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **zebra** 0.5012<br><sub>In picture books, the zebra**[ is]**</sub><br>**owl** 0.4961<br><sub>In many stories, the owl**[ is]**</sub><br>**lion** 0.4957<br><sub>In many stories, the lion**[ is]**</sub> | **owl** 0.2067<br><sub>In many stories, the owl**[ is]**</sub><br>**lion** 0.1903<br><sub>In many stories, the lion**[ is]**</sub><br>**zebra** 0.1838<br><sub>In picture books, the zebra**[ is]**</sub> |
| L14 | **lion** 0.5451<br><sub>In many stories, the lion**[ is]**</sub><br>**owl** 0.5355<br><sub>In many stories, the owl**[ is]**</sub><br>**zebra** 0.5144<br><sub>In picture books, the zebra**[ is]**</sub> | **lion** 0.2185<br><sub>In many stories, the lion**[ is]**</sub><br>**owl** 0.2051<br><sub>In many stories, the owl**[ is]**</sub><br>**pineapple** 0.1535 ◦<br><sub>Hawaii**[ is]**</sub> |
| L21 | **zebra** 0.5981<br><sub>In picture books, the zebra**[ is]**</sub><br>**lion** 0.5804<br><sub>In many stories, the lion**[ is]**</sub><br>**gorilla** 0.5770<br><sub>The gorilla**[ is]**</sub> | **owl** 0.2102<br><sub>In many stories, the owl**[ is]**</sub><br>**lion** 0.2048<br><sub>In many stories, the lion**[ is]**</sub><br>**ambulance** 0.2019<br><sub>Children learn to call for an ambulance by dialing**[ the]**</sub> |
| L27 | **zebra** 0.5566<br><sub>In picture books, the zebra**[ is]**</sub><br>**lion** 0.5526<br><sub>In many stories, the lion**[ is]**</sub><br>**chess** 0.5498 ◦<br><sub>Trapping the king so it cannot escape**[ is]**</sub> | **ambulance** 0.1902<br><sub>Children learn to call for an ambulance by dialing the emergency**[ number]**</sub><br>**ambulance** 0.1604<br><sub>Children learn to call for an ambulance by dialing**[ the]**</sub><br>**ambulance** 0.1541<br><sub>The word on the front of an ambulance**[ is]**</sub> |

</details>

<details><summary><b>chasing</b> <sub>token 47 · position 46 · id 43931</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **badminton** 0.6457 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**soccer** 0.5919 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**balloon** 0.5694 ◦<br><sub>Little ones giggle and**[ chase]**</sub> | **badminton** 0.5439 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**soccer** 0.4814 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**balloon** 0.4528 ◦<br><sub>Little ones giggle and**[ chase]**</sub> |
| L14 | **badminton** 0.6581 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**soccer** 0.6247 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**balloon** 0.6101 ◦<br><sub>Little ones giggle and**[ chase]**</sub> | **badminton** 0.4765 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**soccer** 0.4651 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**balloon** 0.4299 ◦<br><sub>Little ones giggle and**[ chase]**</sub> |
| L21 | **badminton** 0.6928 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**soccer** 0.6684 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**balloon** 0.6309 ◦<br><sub>Little ones giggle and**[ chase]**</sub> | **soccer** 0.5116 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**badminton** 0.5071 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**balloon** 0.4738 ◦<br><sub>Little ones giggle and**[ chase]**</sub> |
| L27 | **badminton** 0.6667 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**soccer** 0.6394 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**balloon** 0.6163 ◦<br><sub>Little ones giggle and**[ chase]**</sub> | **badminton** 0.3918 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**soccer** 0.3912 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**balloon** 0.3441 ◦<br><sub>Little ones giggle and**[ chase]**</sub> |

</details>

<details><summary><b>␣</b> <sub>token 48 · position 47 · id 220</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **soccer** 0.4447 ◦<br><sub>On Saturday mornings, kids in bright jerseys chase**[ the]**</sub><br>**carrot** 0.4120 ◦<br><sub>In storybooks, a rabbit happily munches**[ a]**</sub><br>**balloon** 0.4072 ◦<br><sub>Little ones giggle and chase**[ a]**</sub> | **badminton** 0.2467 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**soccer** 0.2170 ◦<br><sub>On Saturday mornings, kids in bright jerseys chase**[ the]**</sub><br>**soccer** 0.2145 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub> |
| L14 | **kite** 0.4563 ◦<br><sub>A long tail of ribbons trails behind**[ the]**</sub><br>**carrot** 0.4554<br><sub>A raw carrot crunches loudly, while**[ a]**</sub><br>**tractor** 0.4528<br><sub>A tractor pulls**[ a]**</sub> | **seesaw** 0.1827<br><sub>Big brothers sometimes hold the seesaw down to tease**[ little]**</sub><br>**tractor** 0.1618<br><sub>A tractor pulls**[ a]**</sub><br>**harp** 0.1616<br><sub>In a grand concert hall, the golden harp stands beside**[ the]**</sub> |
| L21 | **sofa** 0.4348 ◦<br><sub>Another name for**[ a]**</sub><br>**lamp** 0.4217 ◦<br><sub>Next to**[ the]**</sub><br>**motorcycle** 0.4200 ◦<br><sub>The rider**[ of]**</sub> | **banana** 0.1199<br><sub>In cartoons, someone always slips on a banana peel left on**[ the]**</sub><br>**xylophone** 0.1054<br><sub>Alphabet books often use the xylophone for**[ the]**</sub><br>**tennis** 0.0944<br><sub>Scoring in tennis uses odd words like love**[,]**</sub> |
| L27 | **submarine** 0.4029 ◦<br><sub>A tall tower**[ called]**</sub><br>**peach** 0.3976 ◦<br><sub>A deep groove runs down one side**[ of]**</sub><br>**motorcycle** 0.3967 ◦<br><sub>The rider**[ of]**</sub> | **gymnastics** 0.1006 ◦<br><sub>Flips, cartwheels**[,]**</sub><br>**gymnastics** 0.0818 ◦<br><sub>Flips, cartwheels,**[ and]**</sub><br>**trampoline** 0.0809 ◦<br><sub>Landing softly**[ on]**</sub> |

</details>

<details open><summary><b>001</b> <sub>token 49 · position 48 · id 4119</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **seesaw** 0.2859<br><sub>Big brothers sometimes hold the seesaw down to tease little**[ sisters]**</sub><br>**gorilla** 0.2837<br><sub>People are amazed at how gently a big gorilla cradles its**[ tiny]**</sub><br>**eagle** 0.2795<br><sub>From far up in the sky, an eagle can spot a tiny**[ rabbit]**</sub> | **carrot** 0.1292<br><sub>A raw carrot crunches loudly, while a cooked**[ one]**</sub><br>**seesaw** 0.1239<br><sub>Big brothers sometimes hold the seesaw down to tease**[ little]**</sub><br>**violin** 0.1148 ◦<br><sub>In the orchestra, the**[ first]**</sub> |
| L14 | **violin** 0.3470 ◦<br><sub>In the orchestra, the**[ first]**</sub><br>**seesaw** 0.3443<br><sub>Big brothers sometimes hold the seesaw down to tease little**[ sisters]**</sub><br>**seesaw** 0.3424<br><sub>Big brothers sometimes hold the seesaw down to tease**[ little]**</sub> | **seesaw** 0.1392<br><sub>Big brothers sometimes hold the seesaw down to tease**[ little]**</sub><br>**cello** 0.1302<br><sub>In a string quartet, the cello sits beside the viol**[a]**</sub><br>**violin** 0.1296 ◦<br><sub>In the orchestra, the**[ first]**</sub> |
| L21 | **banjo** 0.4833<br><sub>A banjo player rolls the fingers to play quick runs of**[ notes]**</sub><br>**badminton** 0.4648<br><sub>Players smash the shuttlecock downward to win a badminton**[ point]**</sub><br>**owl** 0.4642<br><sub>Baby owl chicks are called ow**[lets]**</sub> | **pineapple** 0.1214 ◦<br><sub>It takes about two years for**[ one]**</sub><br>**xylophone** 0.1182<br><sub>Alphabet books often use the xylophone for the hard letter**[ X]**</sub><br>**trumpet** 0.1132<br><sub>Uncoiled, the brass tubing of a trumpet stretches about**[ one]**</sub> |
| L27 | **owl** 0.5251<br><sub>An owl hoots softly from the treetops to call to its**[ mate]**</sub><br>**owl** 0.5123<br><sub>Baby owl chicks are called ow**[lets]**</sub><br>**checkers** 0.5113<br><sub>Twelve round, flat pieces of one color belong to each checkers**[ player]**</sub> | **xylophone** 0.1250<br><sub>Alphabet books often use the xylophone for the hard letter**[ X]**</sub><br>**owl** 0.1142<br><sub>An owl hoots softly from the treetops to call to its**[ mate]**</sub><br>**owl** 0.1101<br><sub>Baby owl chicks are called ow**[lets]**</sub> |

</details>

<details><summary><b>.</b> <sub>token 50 · position 49 · id 13</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **eagle** 0.5253<br><sub>From far up in the sky, an eagle can spot a tiny rabbit**[.]**</sub><br>**peach** 0.4588<br><sub>An old Japanese tale tells of a peach that held a tiny baby boy**[.]**</sub><br>**parrot** 0.4455<br><sub>In pirate stories, a parrot often sits on the captain's shoulder**[.]**</sub> | **eagle** 0.2513<br><sub>From far up in the sky, an eagle can spot a tiny rabbit**[.]**</sub><br>**badminton** 0.2196 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**soccer** 0.2016 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub> |
| L14 | **tiger** 0.4500<br><sub>A tiger moves quietly through the tall grass on soft padded feet**[.]**</sub><br>**canoe** 0.4425<br><sub>Two people paddle on opposite sides to keep the canoe moving straight**[.]**</sub><br>**monkey** 0.4413<br><sub>A playful monkey leaps from branch to branch high above the ground**[.]**</sub> | **soccer** 0.1639 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**chess** 0.1605 ◦<br><sub>A computer first beat the world champion**[ at]**</sub><br>**peach** 0.1490<br><sub>An old Japanese tale tells of a peach that held a tiny baby boy**[.]**</sub> |
| L21 | **eagle** 0.3511 ◦<br><sub>Diving fast,**[ the]**</sub><br>**train** 0.3487 ◦<br><sub>Through hills and tunnels**[,]**</sub><br>**airplane** 0.3438 ◦<br><sub>Racing down the runway**[,]**</sub> | **chess** 0.1735<br><sub>Uncles and nieces play chess by the fireplace on snowy after**[no]**</sub><br>**banana** 0.1532<br><sub>In cartoons, someone always slips on a banana peel left on**[ the]**</sub><br>**canoe** 0.1495<br><sub>Two people paddle on opposite sides to keep the canoe moving straight**[.]**</sub> |
| L27 | **chess** 0.2932<br><sub>Uncles and nieces play chess by the fireplace on snowy after**[no]**</sub><br>**pinwheel** 0.2640<br><sub>People have made a pinwheel from paper and pins for hundreds**[ of]**</sub><br>**skating** 0.2547<br><sub>The earliest skating blades were carved from animal bones thousands**[ of]**</sub> | **chess** 0.2283<br><sub>Uncles and nieces play chess by the fireplace on snowy after**[no]**</sub><br>**trampoline** 0.1946 ◦<br><sub>Parents remind kids that only one jumper at**[ a]**</sub><br>**pinwheel** 0.1937<br><sub>People have made a pinwheel from paper and pins for hundreds**[ of]**</sub> |

</details>

### Word by word: the reply

<details><summary><b>As</b> <sub>token 56 · position 55 · id 2170</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.6318 ◦<br><sub>**[As]**</sub><br>**violin** 0.4742 ◦<br><sub>As**[ the]**</sub><br>**giraffe** 0.4293 ◦<br><sub>**[In]**</sub> | **violin** 0.4905 ◦<br><sub>**[As]**</sub><br>**van** 0.2713<br><sub>An ice cream van plays a cheerful tune**[ as]**</sub><br>**violin** 0.2537 ◦<br><sub>As**[ the]**</sub> |
| L14 | **violin** 0.4422 ◦<br><sub>**[As]**</sub><br>**violin** 0.4143 ◦<br><sub>As**[ the]**</sub><br>**baseball** 0.3995<br><sub>The batter swings a wooden bat to hit the baseball**[ as]**</sub> | **violin** 0.3760 ◦<br><sub>**[As]**</sub><br>**baseball** 0.2896<br><sub>The batter swings a wooden bat to hit the baseball**[ as]**</sub><br>**violin** 0.2464 ◦<br><sub>As**[ the]**</sub> |
| L21 | **van** 0.4561<br><sub>An ice cream van plays a cheerful tune**[ as]**</sub><br>**penguin** 0.4326 ◦<br><sub>Children giggle**[ as]**</sub><br>**dominoes** 0.4325 ◦<br><sub>Kids gasp**[ as]**</sub> | **koala** 0.3522<br><sub>Sharp curved claws help the koala grip tree trunks**[ as]**</sub><br>**penguin** 0.3415 ◦<br><sub>Children giggle**[ as]**</sub><br>**violin** 0.3361 ◦<br><sub>**[As]**</sub> |
| L27 | **van** 0.3877<br><sub>An ice cream van plays a cheerful tune**[ as]**</sub><br>**pinwheel** 0.3576 ◦<br><sub>Toddlers squeal with delight**[ as]**</sub><br>**penguin** 0.3489 ◦<br><sub>Children giggle**[ as]**</sub> | **koala** 0.2458<br><sub>Sharp curved claws help the koala grip tree trunks**[ as]**</sub><br>**van** 0.2349<br><sub>An ice cream van plays a cheerful tune**[ as]**</sub><br>**pinwheel** 0.2154 ◦<br><sub>Toddlers squeal with delight**[ as]**</sub> |

</details>

<details><summary><b>the</b> <sub>token 57 · position 56 · id 279</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.7140 ◦<br><sub>As**[ the]**</sub><br>**monkey** 0.5993 ◦<br><sub>Little ones laugh as**[ the]**</sub><br>**pinwheel** 0.5988 ◦<br><sub>Toddlers squeal with delight as**[ the]**</sub> | **violin** 0.5192 ◦<br><sub>As**[ the]**</sub><br>**monkey** 0.2698 ◦<br><sub>Little ones laugh as**[ the]**</sub><br>**train** 0.2660 ◦<br><sub>Children wave from the bridge as**[ the]**</sub> |
| L14 | **violin** 0.5865 ◦<br><sub>As**[ the]**</sub><br>**airplane** 0.5659 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**monkey** 0.5589 ◦<br><sub>Little ones laugh as**[ the]**</sub> | **violin** 0.3222 ◦<br><sub>As**[ the]**</sub><br>**airplane** 0.2192 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**pinwheel** 0.2052 ◦<br><sub>Toddlers squeal with delight as**[ the]**</sub> |
| L21 | **airplane** 0.5281 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**truck** 0.5094 ◦<br><sub>With a loud beep,**[ the]**</sub><br>**hippo** 0.4786 ◦<br><sub>At night,**[ the]**</sub> | **truck** 0.2791 ◦<br><sub>With a loud beep,**[ the]**</sub><br>**airplane** 0.2704 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**saxophone** 0.2203<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub> |
| L27 | **airplane** 0.4349 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**truck** 0.4255 ◦<br><sub>With a loud beep,**[ the]**</sub><br>**hippo** 0.4042 ◦<br><sub>At night,**[ the]**</sub> | **truck** 0.2151 ◦<br><sub>With a loud beep,**[ the]**</sub><br>**airplane** 0.2111 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**saxophone** 0.1752 ◦<br><sub>On late-night city streets**[,]**</sub> |

</details>

<details><summary><b>neon</b> <sub>token 58 · position 57 · id 47752</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **bowling** 0.4549<br><sub>Friends celebrate birthdays at bowling parties with music and flashing**[ lights]**</sub><br>**robot** 0.4235<br><sub>A toy robot has a boxy metal body, bright**[ lights]**</sub><br>**motorcycle** 0.4155 ◦<br><sub>Shiny**[ chrome]**</sub> | **bowling** 0.2859<br><sub>Friends celebrate birthdays at bowling parties with music and flashing**[ lights]**</sub><br>**robot** 0.1985<br><sub>A toy robot has a boxy metal body, bright**[ lights]**</sub><br>**bowling** 0.1976<br><sub>Friends celebrate birthdays at bowling parties with music and**[ flashing]**</sub> |
| L14 | **piano** 0.4263<br><sub>On a concert stage, the shiny black piano waits under bright**[ lights]**</sub><br>**kangaroo** 0.4260<br><sub>Out in the dry Australian outback, a kangaroo bounds over**[ red]**</sub><br>**piano** 0.4257<br><sub>On a concert stage, the shiny black piano waits under**[ bright]**</sub> | **bowling** 0.2216<br><sub>Friends celebrate birthdays at bowling parties with music and flashing**[ lights]**</sub><br>**robot** 0.1961<br><sub>A toy robot has a boxy metal body, bright**[ lights]**</sub><br>**saxophone** 0.1914 ◦<br><sub>On late**[-night]**</sub> |
| L21 | **bowling** 0.3940<br><sub>Friends celebrate birthdays at bowling parties with music and**[ flashing]**</sub><br>**motorcycle** 0.3315<br><sub>Police officers patrol the highway on a motorcycle with**[ flashing]**</sub><br>**piano** 0.3274<br><sub>On a concert stage, the shiny black piano waits under**[ bright]**</sub> | **bowling** 0.2787<br><sub>Friends celebrate birthdays at bowling parties with music and**[ flashing]**</sub><br>**bowling** 0.2516<br><sub>Friends celebrate birthdays at bowling parties with music and flashing**[ lights]**</sub><br>**saxophone** 0.2156 ◦<br><sub>On late-night city streets**[,]**</sub> |
| L27 | **bowling** 0.3594<br><sub>Friends celebrate birthdays at bowling parties with music and**[ flashing]**</sub><br>**motorcycle** 0.3140<br><sub>Police officers patrol the highway on a motorcycle with flashing**[ blue]**</sub><br>**motorcycle** 0.3058<br><sub>Police officers patrol the highway on a motorcycle with**[ flashing]**</sub> | **bowling** 0.2461<br><sub>Friends celebrate birthdays at bowling parties with music and**[ flashing]**</sub><br>**bowling** 0.2000<br><sub>Friends celebrate birthdays at bowling parties with music and flashing**[ lights]**</sub><br>**motorcycle** 0.1628<br><sub>Police officers patrol the highway on a motorcycle with**[ flashing]**</sub> |

</details>

<details><summary><b>-l</b> <sub>token 59 · position 58 · id 2922</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **duck** 0.4651<br><sub>On the village pond, a duck paddles among the**[ l]**</sub><br>**submarine** 0.4397<br><sub>Museum visitors can climb inside a real submarine and see its narrow**[ b]**</sub><br>**puzzle** 0.4318 ◦<br><sub>Grandma keeps a half**[-f]**</sub> | **puzzle** 0.2475 ◦<br><sub>Grandma keeps a half**[-f]**</sub><br>**duck** 0.2460<br><sub>On the village pond, a duck paddles among the**[ l]**</sub><br>**truck** 0.2413 ◦<br><sub>Long**[-h]**</sub> |
| L14 | **truck** 0.4860 ◦<br><sub>Drivers of a long**[-h]**</sub><br>**puzzle** 0.4832 ◦<br><sub>Grandma keeps a half**[-f]**</sub><br>**basketball** 0.4758<br><sub>Fans leap up when a basketball star slam**[-d]**</sub> | **puzzle** 0.3305 ◦<br><sub>Grandma keeps a half**[-f]**</sub><br>**baseball** 0.3243<br><sub>A leather glove helps a baseball fielder catch a fast**[-f]**</sub><br>**truck** 0.3067 ◦<br><sub>Drivers of a long**[-h]**</sub> |
| L21 | **potato** 0.5028<br><sub>A potato is**[ l]**</sub><br>**monkey** 0.5014<br><sub>The zoo gives every monkey ropes,**[ l]**</sub><br>**flamingo** 0.4906<br><sub>Large flocks of flamingo birds gather around warm, salty lakes and**[ l]**</sub> | **potato** 0.4187<br><sub>A potato is**[ l]**</sub><br>**monkey** 0.3941<br><sub>The zoo gives every monkey ropes,**[ l]**</sub><br>**swimming** 0.3738 ◦<br><sub>**[L]**</sub> |
| L27 | **potato** 0.4343<br><sub>A potato is**[ l]**</sub><br>**monkey** 0.4148<br><sub>The zoo gives every monkey ropes,**[ l]**</sub><br>**flamingo** 0.4099<br><sub>Large flocks of flamingo birds gather around warm, salty lakes and**[ l]**</sub> | **potato** 0.4212<br><sub>A potato is**[ l]**</sub><br>**monkey** 0.3969<br><sub>The zoo gives every monkey ropes,**[ l]**</sub><br>**truck** 0.3929<br><sub>A fire truck carries**[ l]**</sub> |

</details>

<details><summary><b>it</b> <sub>token 60 · position 59 · id 275</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **piano** 0.4885<br><sub>On a concert stage, the shiny black piano waits under bright**[ lights]**</sub><br>**bowling** 0.4596<br><sub>Friends celebrate birthdays at bowling parties with music and flashing**[ lights]**</sub><br>**robot** 0.4458<br><sub>A toy robot has a boxy metal body, bright**[ lights]**</sub> | **piano** 0.2932<br><sub>On a concert stage, the shiny black piano waits under bright**[ lights]**</sub><br>**bowling** 0.2832<br><sub>Friends celebrate birthdays at bowling parties with music and flashing**[ lights]**</sub><br>**robot** 0.2708<br><sub>A toy robot has a boxy metal body, bright**[ lights]**</sub> |
| L14 | **gorilla** 0.5197 ◦<br><sub>Deep in the mist**[y]**</sub><br>**panda** 0.4931 ◦<br><sub>High in the mist**[y]**</sub><br>**piano** 0.4636<br><sub>On a concert stage, the shiny black piano waits under bright**[ lights]**</sub> | **piano** 0.2600<br><sub>On a concert stage, the shiny black piano waits under bright**[ lights]**</sub><br>**saxophone** 0.2546 ◦<br><sub>On late**[-night]**</sub><br>**bowling** 0.2537<br><sub>Friends celebrate birthdays at bowling parties with music and flashing**[ lights]**</sub> |
| L21 | **gorilla** 0.4209 ◦<br><sub>Deep in the mist**[y]**</sub><br>**motorcycle** 0.4022 ◦<br><sub>Police officers patrol**[ the]**</sub><br>**panda** 0.4013 ◦<br><sub>High in the mist**[y]**</sub> | **saxophone** 0.2751 ◦<br><sub>On late-night city streets**[,]**</sub><br>**saxophone** 0.2607 ◦<br><sub>On late-night**[ city]**</sub><br>**saxophone** 0.2508<br><sub>On late-night city streets, a saxophone solo drifts**[ from]**</sub> |
| L27 | **gorilla** 0.3606 ◦<br><sub>Deep in the mist**[y]**</sub><br>**motorcycle** 0.3600 ◦<br><sub>Police officers patrol**[ the]**</sub><br>**violin** 0.3586 ◦<br><sub>On a busy**[ city]**</sub> | **violin** 0.2261 ◦<br><sub>On a busy**[ city]**</sub><br>**motorcycle** 0.2196 ◦<br><sub>Police officers patrol**[ the]**</sub><br>**saxophone** 0.2159 ◦<br><sub>On late-night city streets**[,]**</sub> |

</details>

<details><summary><b>city</b> <sub>token 61 · position 60 · id 3363</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.7394 ◦<br><sub>On a busy**[ city]**</sub><br>**saxophone** 0.6905 ◦<br><sub>On late-night**[ city]**</sub><br>**bus** 0.6698 ◦<br><sub>In the**[ city]**</sub> | **violin** 0.5816 ◦<br><sub>On a busy**[ city]**</sub><br>**saxophone** 0.5384 ◦<br><sub>On late-night**[ city]**</sub><br>**bus** 0.5352 ◦<br><sub>In the**[ city]**</sub> |
| L14 | **violin** 0.6495 ◦<br><sub>On a busy**[ city]**</sub><br>**saxophone** 0.6434 ◦<br><sub>On late-night**[ city]**</sub><br>**bus** 0.5754 ◦<br><sub>In the**[ city]**</sub> | **violin** 0.4185 ◦<br><sub>On a busy**[ city]**</sub><br>**saxophone** 0.4044 ◦<br><sub>On late-night**[ city]**</sub><br>**bus** 0.3626 ◦<br><sub>In the**[ city]**</sub> |
| L21 | **saxophone** 0.5556 ◦<br><sub>On late-night**[ city]**</sub><br>**violin** 0.5395 ◦<br><sub>On a busy**[ city]**</sub><br>**bus** 0.4659 ◦<br><sub>In the**[ city]**</sub> | **saxophone** 0.5418 ◦<br><sub>On late-night**[ city]**</sub><br>**violin** 0.5222 ◦<br><sub>On a busy**[ city]**</sub><br>**bus** 0.4651 ◦<br><sub>In the**[ city]**</sub> |
| L27 | **violin** 0.4917 ◦<br><sub>On a busy**[ city]**</sub><br>**saxophone** 0.4658 ◦<br><sub>On late-night**[ city]**</sub><br>**bus** 0.3921 ◦<br><sub>In the**[ city]**</sub> | **violin** 0.4284 ◦<br><sub>On a busy**[ city]**</sub><br>**saxophone** 0.3862 ◦<br><sub>On late-night**[ city]**</sub><br>**bus** 0.3442 ◦<br><sub>In the**[ city]**</sub> |

</details>

<details><summary><b>streets</b> <sub>token 62 · position 61 · id 14708</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **saxophone** 0.7383 ◦<br><sub>On late-night city**[ streets]**</sub><br>**taxi** 0.6759 ◦<br><sub>On busy downtown**[ streets]**</sub><br>**van** 0.5554 ◦<br><sub>On narrow neighborhood**[ streets]**</sub> | **saxophone** 0.5860 ◦<br><sub>On late-night city**[ streets]**</sub><br>**taxi** 0.4360 ◦<br><sub>On busy downtown**[ streets]**</sub><br>**accordion** 0.3241 ◦<br><sub>**[Street]**</sub> |
| L14 | **saxophone** 0.6262 ◦<br><sub>On late-night city**[ streets]**</sub><br>**taxi** 0.5881 ◦<br><sub>On busy downtown**[ streets]**</sub><br>**van** 0.5048 ◦<br><sub>On narrow neighborhood**[ streets]**</sub> | **saxophone** 0.3863 ◦<br><sub>On late-night city**[ streets]**</sub><br>**taxi** 0.3022 ◦<br><sub>On busy downtown**[ streets]**</sub><br>**van** 0.2235<br><sub>An ice cream van plays a cheerful tune as it drives down the**[ street]**</sub> |
| L21 | **saxophone** 0.4654 ◦<br><sub>On late-night city**[ streets]**</sub><br>**taxi** 0.4202 ◦<br><sub>On busy downtown**[ streets]**</sub><br>**bowling** 0.3833<br><sub>At the bowling alley, rows of glossy wooden**[ lanes]**</sub> | **saxophone** 0.4045 ◦<br><sub>On late-night city**[ streets]**</sub><br>**taxi** 0.3201 ◦<br><sub>On busy downtown**[ streets]**</sub><br>**van** 0.2370 ◦<br><sub>On narrow neighborhood**[ streets]**</sub> |
| L27 | **bowling** 0.3973<br><sub>At the bowling alley, rows of glossy wooden**[ lanes]**</sub><br>**saxophone** 0.3792 ◦<br><sub>On late-night city**[ streets]**</sub><br>**bus** 0.3528<br><sub>Inside the bus, rows of padded**[ seats]**</sub> | **saxophone** 0.2782 ◦<br><sub>On late-night city**[ streets]**</sub><br>**bowling** 0.2186<br><sub>At the bowling alley, rows of glossy wooden**[ lanes]**</sub><br>**taxi** 0.2092 ◦<br><sub>On busy downtown**[ streets]**</sub> |

</details>

<details><summary><b>blurred</b> <sub>token 63 · position 62 · id 73500</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **skating** 0.5751<br><sub>Figure skaters spin so fast during skating shows that they look like bl**[urs]**</sub><br>**violin** 0.3562 ◦<br><sub>As the bow gl**[ides]**</sub><br>**train** 0.3559<br><sub>Children wave from the bridge as the train r**[umbles]**</sub> | **skating** 0.5043<br><sub>Figure skaters spin so fast during skating shows that they look like bl**[urs]**</sub><br>**lion** 0.1854<br><sub>The sandy golden fur of a lion**[ blends]**</sub><br>**violin** 0.1724 ◦<br><sub>As the bow gl**[ides]**</sub> |
| L14 | **skating** 0.4668<br><sub>Figure skaters spin so fast during skating shows that they look like bl**[urs]**</sub><br>**train** 0.4017<br><sub>Children wave from the bridge as the train r**[umbles]**</sub><br>**tractor** 0.4010<br><sub>Out in the wheat fields, a tractor r**[umbles]**</sub> | **skating** 0.2961<br><sub>Figure skaters spin so fast during skating shows that they look like bl**[urs]**</sub><br>**lion** 0.1835<br><sub>The sandy golden fur of a lion**[ blends]**</sub><br>**airplane** 0.1751<br><sub>From the window seat, kids watch the airplane wing**[ slice]**</sub> |
| L21 | **skating** 0.4352<br><sub>Figure skaters spin so fast during skating shows that they look like bl**[urs]**</sub><br>**train** 0.4131<br><sub>Children wave from the bridge as the train r**[umbles]**</sub><br>**scooter** 0.4028<br><sub>Along the boardwalk, a scooter z**[ips]**</sub> | **skating** 0.3751<br><sub>Figure skaters spin so fast during skating shows that they look like bl**[urs]**</sub><br>**lion** 0.2721<br><sub>The sandy golden fur of a lion**[ blends]**</sub><br>**skating** 0.2513<br><sub>Figure skaters spin so fast during skating shows that they look like**[ bl]**</sub> |
| L27 | **scooter** 0.4704<br><sub>Along the boardwalk, a scooter z**[ips]**</sub><br>**train** 0.4549<br><sub>Children wave from the bridge as the train r**[umbles]**</sub><br>**robot** 0.3956<br><sub>A vacuum robot zoom**[s]**</sub> | **skating** 0.2532<br><sub>Figure skaters spin so fast during skating shows that they look like bl**[urs]**</sub><br>**scooter** 0.2402<br><sub>Along the boardwalk, a scooter z**[ips]**</sub><br>**train** 0.2333<br><sub>Children wave from the bridge as the train r**[umbles]**</sub> |

</details>

<details><summary><b>by</b> <sub>token 64 · position 63 · id 555</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **train** 0.5444<br><sub>Children wave from the bridge as the train rumbles**[ past]**</sub><br>**scooter** 0.5223<br><sub>Along the boardwalk, a scooter zips**[ past]**</sub><br>**canoe** 0.5082<br><sub>On a quiet river, a canoe glides**[ past]**</sub> | **train** 0.3955<br><sub>Children wave from the bridge as the train rumbles**[ past]**</sub><br>**scooter** 0.3743<br><sub>Along the boardwalk, a scooter zips**[ past]**</sub><br>**canoe** 0.3625<br><sub>On a quiet river, a canoe glides**[ past]**</sub> |
| L14 | **scooter** 0.4444<br><sub>Along the boardwalk, a scooter zips**[ past]**</sub><br>**scooter** 0.4406<br><sub>Along the boardwalk, a scooter zips past people strolling**[ by]**</sub><br>**train** 0.4301<br><sub>Children wave from the bridge as the train rumbles**[ past]**</sub> | **scooter** 0.2441<br><sub>Along the boardwalk, a scooter zips past people strolling**[ by]**</sub><br>**scooter** 0.2242<br><sub>Along the boardwalk, a scooter zips**[ past]**</sub><br>**marbles** 0.2125<br><sub>In toy shops, jars of marbles glitter**[ by]**</sub> |
| L21 | **scooter** 0.3922<br><sub>Along the boardwalk, a scooter zips past people strolling**[ by]**</sub><br>**train** 0.3561<br><sub>Children wave from the bridge as the train rumbles**[ past]**</sub><br>**scooter** 0.3512<br><sub>Along the boardwalk, a scooter zips**[ past]**</sub> | **scooter** 0.2751<br><sub>Along the boardwalk, a scooter zips past people strolling**[ by]**</sub><br>**marbles** 0.2111<br><sub>In toy shops, jars of marbles glitter**[ by]**</sub><br>**train** 0.2090<br><sub>Children wave from the bridge as the train rumbles**[ past]**</sub> |
| L27 | **train** 0.4320<br><sub>Children wave from the bridge as the train rumbles**[ past]**</sub><br>**scooter** 0.4206<br><sub>Along the boardwalk, a scooter zips past people strolling**[ by]**</sub><br>**scooter** 0.4069<br><sub>Along the boardwalk, a scooter zips**[ past]**</sub> | **scooter** 0.2162<br><sub>Along the boardwalk, a scooter zips past people strolling**[ by]**</sub><br>**train** 0.1924<br><sub>Children wave from the bridge as the train rumbles**[ past]**</sub><br>**marbles** 0.1889<br><sub>In toy shops, jars of marbles glitter**[ by]**</sub> |

</details>

<details><summary><b>,</b> <sub>token 65 · position 64 · id 11</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.5352 ◦<br><sub>As the bow glides across its strings**[,]**</sub><br>**saxophone** 0.4905 ◦<br><sub>On late-night city streets**[,]**</sub><br>**taxi** 0.4768 ◦<br><sub>On busy downtown streets**[,]**</sub> | **violin** 0.2821 ◦<br><sub>As the bow glides across its strings**[,]**</sub><br>**airplane** 0.1713 ◦<br><sub>Racing down the runway**[,]**</sub><br>**train** 0.1505<br><sub>Children wave from the bridge as the train rumbles past below them**[.]**</sub> |
| L14 | **airplane** 0.3988 ◦<br><sub>High above the clouds**[,]**</sub><br>**violin** 0.3974 ◦<br><sub>As the bow glides across its strings**[,]**</sub><br>**balloon** 0.3952 ◦<br><sub>High over the countryside**[,]**</sub> | **submarine** 0.1376<br><sub>Deep below the ocean waves, a submarine travels quietly through the dark**[.]**</sub><br>**canoe** 0.1269<br><sub>With gentle strokes, the canoe slips silently across the still water**[.]**</sub><br>**monkey** 0.1236 ◦<br><sub>Nimble hands and a curious face help**[ a]**</sub> |
| L21 | **submarine** 0.2721 ◦<br><sub>At the naval base**[,]**</sub><br>**rocket** 0.2681 ◦<br><sub>At the launch pad**[,]**</sub><br>**airplane** 0.2639 ◦<br><sub>High above the clouds**[,]**</sub> | **submarine** 0.1624<br><sub>Deep below the ocean waves, a submarine travels quietly through the dark**[.]**</sub><br>**submarine** 0.1539 ◦<br><sub>At the naval base**[,]**</sub><br>**taxi** 0.1345<br><sub>Inside the taxi**[,]**</sub> |
| L27 | **submarine** 0.2445 ◦<br><sub>At the naval base**[,]**</sub><br>**truck** 0.2237 ◦<br><sub>With a loud beep**[,]**</sub><br>**rocket** 0.2228 ◦<br><sub>With a mighty roar**[,]**</sub> | **submarine** 0.1405 ◦<br><sub>At the naval base**[,]**</sub><br>**swan** 0.0956<br><sub>In a famous ballet, every swan is played by**[ a]**</sub><br>**submarine** 0.0925 ◦<br><sub>At the naval base,**[ a]**</sub> |

</details>

<details><summary><b>␣</b> <sub>token 66 · position 65 · id 220</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **gorilla** 0.4102 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub><br>**saxophone** 0.4074 ◦<br><sub>On late-night city streets,**[ a]**</sub><br>**submarine** 0.4055 ◦<br><sub>Deep below the ocean waves,**[ a]**</sub> | **seesaw** 0.1117<br><sub>Big brothers sometimes hold the seesaw down to tease**[ little]**</sub><br>**bicycle** 0.1067<br><sub>Learning to ride a bicycle is a proud moment for**[ many]**</sub><br>**gorilla** 0.1063 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub> |
| L14 | **zebra** 0.2972 ◦<br><sub>On the savanna, a**[ z]**</sub><br>**banjo** 0.2972 ◦<br><sub>In bluegrass bands,**[ the]**</sub><br>**airplane** 0.2851 ◦<br><sub>Racing down the runway,**[ the]**</sub> | **zebra** 0.1216 ◦<br><sub>On the savanna, a**[ z]**</sub><br>**submarine** 0.1073 ●<br><sub>Deep below the ocean waves, a**[ submarine]**</sub><br>**cello** 0.1015<br><sub>In a string quartet, the cello sits beside the**[ viol]**</sub> |
| L21 | **train** 0.4191 ◦<br><sub>Before leaving the station,**[ the]**</sub><br>**motorcycle** 0.4186 ◦<br><sub>The rider**[ of]**</sub><br>**sofa** 0.4144 ◦<br><sub>Another name for**[ a]**</sub> | **yo-yo** 0.1487<br><sub>A famous yo-yo trick called walk the dog rolls**[ the]**</sub><br>**parrot** 0.1423 ◦<br><sub>Two toes point forward and**[ two]**</sub><br>**guitar** 0.1236<br><sub>Around the campfire, a guitar is passed from friend**[ to]**</sub> |
| L27 | **pinwheel** 0.2453<br><sub>Four curled points meet at a pin in the pinwheel center**[.]**</sub><br>**motorcycle** 0.2451 ◦<br><sub>The rider**[ of]**</sub><br>**parrot** 0.2405<br><sub>In pirate stories, a parrot often sits on the**[ captain]**</sub> | **ukulele** 0.1036<br><sub>A ukulele is a small, light string instrument with**[ just]**</sub><br>**pinwheel** 0.0991<br><sub>Four curled points meet at a pin in the pinwheel center**[.]**</sub><br>**parrot** 0.0877 ◦<br><sub>Two toes point forward and**[ two]**</sub> |

</details>

<details open><summary><b>004</b> <sub>token 67 · position 66 · id 8759</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **robot** 0.2574 ●<br><sub>On distant planets, a**[ robot]**</sub><br>**violin** 0.2551<br><sub>A violin is small and wooden, with**[ four]**</sub><br>**ambulance** 0.2509 ◦<br><sub>During school visits, param**[edics]**</sub> | **pinwheel** 0.1454 ◦<br><sub>**[Four]**</sub><br>**violin** 0.1431<br><sub>A violin is small and wooden, with**[ four]**</sub><br>**chair** 0.1428<br><sub>A chair has**[ four]**</sub> |
| L14 | **submarine** 0.2242<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**whistle** 0.2171 ◦<br><sub>On the sports field, the**[ referee]**</sub><br>**tractor** 0.2150 ●<br><sub>Out in the wheat fields, a**[ tractor]**</sub> | **tiger** 0.1088<br><sub>A tiger moves quietly**[ through]**</sub><br>**baseball** 0.1069<br><sub>A leather glove helps a baseball field**[er]**</sub><br>**canoe** 0.1036 ●<br><sub>With gentle strokes, the**[ canoe]**</sub> |
| L21 | **airplane** 0.2577 ◦<br><sub>Racing down the runway**[,]**</sub><br>**airplane** 0.2547<br><sub>Racing down the runway, the airplane lifts its nose**[ and]**</sub><br>**airplane** 0.2369 ●<br><sub>Racing down the runway, the**[ airplane]**</sub> | **airplane** 0.1702 ◦<br><sub>Racing down the runway**[,]**</sub><br>**airplane** 0.1331 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**submarine** 0.1225<br><sub>Deep below the ocean waves, a submarine travels quietly through the dark**[.]**</sub> |
| L27 | **airplane** 0.2783 ●<br><sub>Racing down the runway, the**[ airplane]**</sub><br>**helicopter** 0.2667 ●<br><sub>Over busy highways, a news**[ helicopter]**</sub><br>**cello** 0.2608<br><sub>On stage, the cello**[ player]**</sub> | **cello** 0.1894<br><sub>On stage, the cello**[ player]**</sub><br>**airplane** 0.1705 ●<br><sub>Racing down the runway, the**[ airplane]**</sub><br>**submarine** 0.1415<br><sub>From below the surface, the submarine**[ crew]**</sub> |

</details>

<details><summary><b>'s</b> <sub>token 68 · position 67 · id 596</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.4277<br><sub>Tucked under the chin, the violin rests on the player**['s]**</sub><br>**parrot** 0.4136<br><sub>In pirate stories, a parrot often sits on the captain**['s]**</sub><br>**swan** 0.4066<br><sub>Snowy white feathers cover the swan, and**[ its]**</sub> | **violin** 0.3165<br><sub>Tucked under the chin, the violin rests on the player**['s]**</sub><br>**monkey** 0.2973<br><sub>Friends groom each other, and a monkey will pick bits from a friend**['s]**</sub><br>**parrot** 0.2807<br><sub>In pirate stories, a parrot often sits on the captain**['s]**</sub> |
| L14 | **swan** 0.4002<br><sub>Snowy white feathers cover the swan, and**[ its]**</sub><br>**eagle** 0.3934<br><sub>Diving fast, the eagle snatches a fish from the river with**[ its]**</sub><br>**airplane** 0.3841 ◦<br><sub>Racing down the runway,**[ the]**</sub> | **archery** 0.2576 ◦<br><sub>Campers cheer when a friend**['s]**</sub><br>**monkey** 0.2572<br><sub>Friends groom each other, and a monkey will pick bits from a friend**['s]**</sub><br>**koala** 0.2527<br><sub>Each young koala, called a joey, rides inside its mother**['s]**</sub> |
| L21 | **airplane** 0.3934 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**motorcycle** 0.3658 ◦<br><sub>Shiny chrome pipes and**[ a]**</sub><br>**eagle** 0.3655<br><sub>Diving fast, the eagle snatches a fish from the river with**[ its]**</sub> | **airplane** 0.2010 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**swan** 0.1775<br><sub>Snowy white feathers cover the swan, and**[ its]**</sub><br>**saxophone** 0.1716 ◦<br><sub>On late-night city streets,**[ a]**</sub> |
| L27 | **airplane** 0.3299 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**motorcycle** 0.3039 ◦<br><sub>Shiny chrome pipes and**[ a]**</sub><br>**eagle** 0.2940<br><sub>Diving fast, the eagle snatches a fish from the river with**[ its]**</sub> | **airplane** 0.1709 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**eagle** 0.1415<br><sub>Diving fast, the eagle snatches a fish from the river with**[ its]**</sub><br>**saxophone** 0.1384<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub> |

</details>

<details><summary><b>eyes</b> <sub>token 69 · position 68 · id 6548</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **hippo** 0.6043<br><sub>To stay cool, a hippo rests in the water with only its**[ eyes]**</sub><br>**owl** 0.5779<br><sub>An owl has big round**[ eyes]**</sub><br>**doll** 0.4891<br><sub>Some kinds of doll have**[ eyes]**</sub> | **hippo** 0.4501<br><sub>To stay cool, a hippo rests in the water with only its**[ eyes]**</sub><br>**owl** 0.4201<br><sub>An owl has big round**[ eyes]**</sub><br>**onion** 0.3400<br><sub>Chopping an onion releases a gas that makes people's**[ eyes]**</sub> |
| L14 | **owl** 0.4555<br><sub>An owl has big round**[ eyes]**</sub><br>**onion** 0.4496<br><sub>Chopping an onion releases a gas that makes people's**[ eyes]**</sub><br>**zebra** 0.4450<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub> | **owl** 0.3170<br><sub>An owl has big round**[ eyes]**</sub><br>**onion** 0.3105<br><sub>Chopping an onion releases a gas that makes people's**[ eyes]**</sub><br>**doll** 0.3037<br><sub>Some kinds of doll have**[ eyes]**</sub> |
| L21 | **zebra** 0.3816<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**owl** 0.3296<br><sub>An owl has big round**[ eyes]**</sub><br>**doll** 0.3283<br><sub>Some kinds of doll have**[ eyes]**</sub> | **zebra** 0.3408<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**owl** 0.3324<br><sub>An owl has big round**[ eyes]**</sub><br>**doll** 0.3303<br><sub>Some kinds of doll have**[ eyes]**</sub> |
| L27 | **zebra** 0.2678<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**doll** 0.2571<br><sub>Some kinds of doll have**[ eyes]**</sub><br>**owl** 0.2502<br><sub>An owl has big round**[ eyes]**</sub> | **doll** 0.2210<br><sub>Some kinds of doll have**[ eyes]**</sub><br>**zebra** 0.2124<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**owl** 0.2001<br><sub>An owl has big round**[ eyes]**</sub> |

</details>

<details><summary><b>locked</b> <sub>token 70 · position 69 · id 16447</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **piano** 0.3046<br><sub>Inside a grand piano, felt hammers strike**[ tight]**</sub><br>**eagle** 0.2951<br><sub>From far up in the sky, an eagle can**[ spot]**</sub><br>**archery** 0.2939<br><sub>Campers cheer when a friend's archery arrow**[ lands]**</sub> | **hippo** 0.1842<br><sub>To stay cool, a hippo rests in the water with only its**[ eyes]**</sub><br>**owl** 0.1803<br><sub>An owl has big round**[ eyes]**</sub><br>**doll** 0.1524<br><sub>Some kinds of doll have eyes that**[ close]**</sub> |
| L14 | **boat** 0.3597 ◦<br><sub>Tall white sails**[ catch]**</sub><br>**submarine** 0.3504<br><sub>From below the surface, the submarine crew pe**[eks]**</sub><br>**canoe** 0.3443<br><sub>With gentle strokes, the canoe**[ slips]**</sub> | **airplane** 0.1634 ◦<br><sub>Travelers**[ buckle]**</sub><br>**shelf** 0.1495<br><sub>A shelf is a flat board**[ fixed]**</sub><br>**archery** 0.1487<br><sub>Campers cheer when a friend's archery arrow**[ lands]**</sub> |
| L21 | **lion** 0.2569<br><sub>The sandy golden fur of a lion**[ blends]**</sub><br>**robot** 0.2550<br><sub>A vacuum robot zoom**[s]**</sub><br>**zebra** 0.2476<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub> | **zebra** 0.1646<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**eagle** 0.1519 ◦<br><sub>Bird watchers use bin**[ocular]**</sub><br>**gymnastics** 0.1490 ◦<br><sub>Balancing on a narrow beam takes great**[ focus]**</sub> |
| L27 | **lion** 0.3261<br><sub>The sandy golden fur of a lion**[ blends]**</sub><br>**helicopter** 0.3194<br><sub>Over busy highways, a news helicopter h**[overs]**</sub><br>**violin** 0.3178 ◦<br><sub>As the bow gl**[ides]**</sub> | **seesaw** 0.1773<br><sub>Handles at each end of the seesaw give riders something to**[ hold]**</sub><br>**koala** 0.1527<br><sub>Sharp curved claws help the koala**[ grip]**</sub><br>**lion** 0.1501<br><sub>The sandy golden fur of a lion**[ blends]**</sub> |

</details>

<details><summary><b>onto</b> <sub>token 71 · position 70 · id 8800</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **eagle** 0.4088<br><sub>From far up in the sky, an eagle can**[ spot]**</sub><br>**duck** 0.3460<br><sub>Tipping upside down, a duck reaches**[ for]**</sub><br>**penguin** 0.3330<br><sub>A hungry penguin dives deep**[ into]**</sub> | **eagle** 0.2451<br><sub>From far up in the sky, an eagle can**[ spot]**</sub><br>**zebra** 0.1759<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**eagle** 0.1612<br><sub>From far up in the sky, an eagle can spot**[ a]**</sub> |
| L14 | **rocket** 0.3688<br><sub>With a mighty roar, the rocket blasts off and climbs**[ toward]**</sub><br>**lamp** 0.3650<br><sub>On the desk, a small lamp shines**[ on]**</sub><br>**robin** 0.3615<br><sub>Tilting its head, the robin listens**[ for]**</sub> | **eagle** 0.1631<br><sub>From far up in the sky, an eagle can**[ spot]**</sub><br>**eagle** 0.1548<br><sub>From far up in the sky, an eagle can spot**[ a]**</sub><br>**eagle** 0.1448 ◦<br><sub>Bird watchers use binoculars to follow**[ an]**</sub> |
| L21 | **kite** 0.3167 ◦<br><sub>A long tail of ribbons trails**[ behind]**</sub><br>**owl** 0.3098<br><sub>An owl hoots softly from the treetops to call**[ to]**</sub><br>**violin** 0.2945<br><sub>Tucked under the chin, the violin rests**[ on]**</sub> | **submarine** 0.1678<br><sub>Deep below the ocean waves, a submarine travels quietly through the dark**[.]**</sub><br>**eagle** 0.1678<br><sub>From far up in the sky, an eagle can**[ spot]**</sub><br>**kite** 0.1452 ◦<br><sub>A long tail of ribbons trails**[ behind]**</sub> |
| L27 | **violin** 0.4513 ◦<br><sub>As the bow glides**[ across]**</sub><br>**truck** 0.4459 ◦<br><sub>With a loud beep**[,]**</sub><br>**peach** 0.4447 ◦<br><sub>A deep groove runs down one side**[ of]**</sub> | **archery** 0.1409<br><sub>Campers cheer when a friend's archery arrow lands**[ near]**</sub><br>**archery** 0.1388<br><sub>Steady breathing and a calm aim help archery shots**[ hit]**</sub><br>**archery** 0.1367<br><sub>Steady breathing and a calm aim help archery shots hit**[ the]**</sub> |

</details>

<details><summary><b>␣</b> <sub>token 72 · position 71 · id 220</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **cello** 0.3836<br><sub>In a string quartet, the cello sits beside**[ the]**</sub><br>**harp** 0.3815<br><sub>In a grand concert hall, the golden harp stands beside**[ the]**</sub><br>**flute** 0.3644<br><sub>Held sideways, the flute rests against the chin and points to**[ the]**</sub> | **seesaw** 0.1845<br><sub>Big brothers sometimes hold the seesaw down to tease**[ little]**</sub><br>**cello** 0.1478<br><sub>In a string quartet, the cello sits beside**[ the]**</sub><br>**cello** 0.1374<br><sub>In a string quartet, the cello sits beside the viola**[ and]**</sub> |
| L14 | **cello** 0.3180<br><sub>In a string quartet, the cello sits beside**[ the]**</sub><br>**seesaw** 0.2944<br><sub>Big brothers sometimes hold the seesaw down to tease**[ little]**</sub><br>**owl** 0.2892<br><sub>An owl hoots softly from the treetops to call to**[ its]**</sub> | **seesaw** 0.1381<br><sub>Big brothers sometimes hold the seesaw down to tease**[ little]**</sub><br>**cello** 0.1325<br><sub>In a string quartet, the cello sits beside**[ the]**</sub><br>**tennis** 0.1029<br><sub>Scoring in tennis uses odd words like love, deuce,**[ and]**</sub> |
| L21 | **motorcycle** 0.3788 ◦<br><sub>The rider**[ of]**</sub><br>**sofa** 0.3740 ◦<br><sub>Another name for**[ a]**</sub><br>**golf** 0.3739<br><sub>On a green rolling course, golf players walk from hole**[ to]**</sub> | **guitar** 0.1424<br><sub>Around the campfire, a guitar is passed from friend**[ to]**</sub><br>**parrot** 0.1402 ◦<br><sub>Two toes point forward and**[ two]**</sub><br>**xylophone** 0.1299<br><sub>Shorter bars on a xylophone make higher notes than the**[ long]**</sub> |
| L27 | **monkey** 0.3033<br><sub>A playful monkey leaps from branch**[ to]**</sub><br>**golf** 0.2955<br><sub>On a green rolling course, golf players walk from hole**[ to]**</sub><br>**guitar** 0.2927<br><sub>Around the campfire, a guitar is passed from friend**[ to]**</sub> | **monkey** 0.1152<br><sub>A playful monkey leaps from branch**[ to]**</sub><br>**golf** 0.0908<br><sub>On a green rolling course, golf players walk from hole**[ to]**</sub><br>**parrot** 0.0904 ◦<br><sub>Two toes point forward and**[ two]**</sub> |

</details>

<details open><summary><b>001</b> <sub>token 73 · position 72 · id 4119</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **eagle** 0.3308<br><sub>From far up in the sky, an eagle can spot a tiny**[ rabbit]**</sub><br>**owl** 0.2972<br><sub>At night, the owl flies silently while hunting for**[ mice]**</sub><br>**zebra** 0.2828<br><sub>In picture books, the zebra**[ is]**</sub> | **seesaw** 0.1298<br><sub>Big brothers sometimes hold the seesaw down to tease**[ little]**</sub><br>**carrot** 0.1281<br><sub>A raw carrot crunches loudly, while a cooked**[ one]**</sub><br>**pineapple** 0.1095 ◦<br><sub>It takes about two years for**[ one]**</sub> |
| L14 | **eagle** 0.2814<br><sub>From far up in the sky, an eagle can spot a tiny**[ rabbit]**</sub><br>**checkers** 0.2754 ◦<br><sub>Jumping over an**[ opponent]**</sub><br>**owl** 0.2660<br><sub>An owl hoots softly from the treetops to call to its**[ mate]**</sub> | **eagle** 0.1622<br><sub>From far up in the sky, an eagle can spot a tiny**[ rabbit]**</sub><br>**monkey** 0.1204<br><sub>Friends groom each other, and a monkey will pick bits from a friend**['s]**</sub><br>**doll** 0.1178<br><sub>Grandmothers often pass down a treasured doll to their**[ grandchildren]**</sub> |
| L21 | **motorcycle** 0.2767<br><sub>Shiny chrome pipes and a roaring engine make a motorcycle easy to**[ spot]**</sub><br>**scooter** 0.2706<br><sub>Along the boardwalk, a scooter zips past**[ people]**</sub><br>**guitar** 0.2680<br><sub>Around the campfire, a guitar is passed from friend to**[ friend]**</sub> | **eagle** 0.1867<br><sub>From far up in the sky, an eagle can spot a tiny**[ rabbit]**</sub><br>**motorcycle** 0.1545<br><sub>Shiny chrome pipes and a roaring engine make a motorcycle easy to**[ spot]**</sub><br>**saxophone** 0.1504<br><sub>On late-night city streets, a saxophone solo drifts**[ from]**</sub> |
| L27 | **motorcycle** 0.4199<br><sub>Shiny chrome pipes and a roaring engine make a motorcycle easy to**[ spot]**</sub><br>**monkey** 0.3978<br><sub>A playful monkey leaps from branch to**[ branch]**</sub><br>**violin** 0.3920<br><sub>Tucked under the chin, the violin rests on the**[ player]**</sub> | **motorcycle** 0.1892<br><sub>Shiny chrome pipes and a roaring engine make a motorcycle easy to**[ spot]**</sub><br>**eagle** 0.1572<br><sub>From far up in the sky, an eagle can spot a tiny**[ rabbit]**</sub><br>**bowling** 0.1456<br><sub>At the bowling alley, rows of glossy wooden lanes stretch toward the**[ pins]**</sub> |

</details>

<details><summary><b>'s</b> <sub>token 74 · position 73 · id 596</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **monkey** 0.4765<br><sub>Friends groom each other, and a monkey will pick bits from a friend**['s]**</sub><br>**koala** 0.4662<br><sub>Each young koala, called a joey, rides inside its mother**['s]**</sub><br>**checkers** 0.4654 ◦<br><sub>Jumping over an opponent**['s]**</sub> | **checkers** 0.3555 ◦<br><sub>Jumping over an opponent**['s]**</sub><br>**monkey** 0.3447<br><sub>Friends groom each other, and a monkey will pick bits from a friend**['s]**</sub><br>**koala** 0.3328<br><sub>Each young koala, called a joey, rides inside its mother**['s]**</sub> |
| L14 | **checkers** 0.4581 ◦<br><sub>Jumping over an opponent**['s]**</sub><br>**monkey** 0.4326<br><sub>Friends groom each other, and a monkey will pick bits from a friend**['s]**</sub><br>**koala** 0.4286<br><sub>Each young koala, called a joey, rides inside its mother**['s]**</sub> | **monkey** 0.3463<br><sub>Friends groom each other, and a monkey will pick bits from a friend**['s]**</sub><br>**koala** 0.3134<br><sub>Each young koala, called a joey, rides inside its mother**['s]**</sub><br>**checkers** 0.3114 ◦<br><sub>Jumping over an opponent**['s]**</sub> |
| L21 | **saxophone** 0.4002<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**swan** 0.3392 ◦<br><sub>Black feathers and**[ a]**</sub><br>**kite** 0.3380 ◦<br><sub>A long tail of ribbons trails behind**[ the]**</sub> | **saxophone** 0.2724<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**kite** 0.2145 ◦<br><sub>A long tail of ribbons trails behind**[ the]**</sub><br>**saxophone** 0.2136<br><sub>On late-night city streets, a saxophone solo drifts**[ from]**</sub> |
| L27 | **saxophone** 0.3582<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**swan** 0.3579 ◦<br><sub>Black feathers and**[ a]**</sub><br>**motorcycle** 0.3345 ◦<br><sub>Shiny chrome pipes and**[ a]**</sub> | **saxophone** 0.2293<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**saxophone** 0.1766<br><sub>On late-night city streets, a saxophone solo drifts**[ from]**</sub><br>**kite** 0.1643 ◦<br><sub>A long tail of ribbons trails behind**[ the]**</sub> |

</details>

<details><summary><b>fleeing</b> <sub>token 75 · position 74 · id 50387</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **balloon** 0.4955 ◦<br><sub>Little ones giggle and chase a**[ runaway]**</sub><br>**zebra** 0.4350<br><sub>When it senses trouble, a zebra kicks hard and runs**[ away]**</sub><br>**dominoes** 0.4040 ◦<br><sub>Kids gasp as a whole room of**[ falling]**</sub> | **balloon** 0.3486 ◦<br><sub>Little ones giggle and chase a**[ runaway]**</sub><br>**zebra** 0.3443<br><sub>When it senses trouble, a zebra kicks hard and runs**[ away]**</sub><br>**zebra** 0.2485<br><sub>When it senses trouble, a zebra kicks hard and**[ runs]**</sub> |
| L14 | **baseball** 0.4465<br><sub>A leather glove helps a baseball fielder catch a fast-f**[lying]**</sub><br>**balloon** 0.4223 ◦<br><sub>Little ones giggle and chase a**[ runaway]**</sub><br>**dominoes** 0.3622 ◦<br><sub>Kids gasp as a whole room of**[ falling]**</sub> | **baseball** 0.2409<br><sub>A leather glove helps a baseball fielder catch a fast-f**[lying]**</sub><br>**balloon** 0.2354 ◦<br><sub>Little ones giggle and chase a**[ runaway]**</sub><br>**zebra** 0.1953<br><sub>When it senses trouble, a zebra kicks hard and runs**[ away]**</sub> |
| L21 | **lamp** 0.3073<br><sub>Long before electricity, an oil lamp burned with a small flick**[ering]**</sub><br>**balloon** 0.2915 ◦<br><sub>Little ones giggle and chase a**[ runaway]**</sub><br>**zebra** 0.2742<br><sub>On the savanna, a zebra shows off its**[ striped]**</sub> | **saxophone** 0.1953 ◦<br><sub>On late-night city streets,**[ a]**</sub><br>**swan** 0.1866 ◦<br><sub>Among the reeds at the edge of the river,**[ a]**</sub><br>**saxophone** 0.1739<br><sub>On late-night city streets, a saxophone solo drifts**[ from]**</sub> |
| L27 | **zebra** 0.3124<br><sub>On the savanna, a zebra shows off its**[ striped]**</sub><br>**volleyball** 0.2931<br><sub>A powerful volleyball spike can shoot downward faster than a**[ speeding]**</sub><br>**balloon** 0.2922 ◦<br><sub>Little ones giggle and chase a**[ runaway]**</sub> | **saxophone** 0.1622<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**saxophone** 0.1513 ◦<br><sub>On late-night city streets,**[ a]**</sub><br>**robot** 0.1481<br><sub>A toy robot has a box**[y]**</sub> |

</details>

<details><summary><b>figure</b> <sub>token 76 · position 75 · id 7216</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **swimming** 0.3314<br><sub>Kicking legs and pulling arms push a swimming**[ child]**</sub><br>**eagle** 0.3309<br><sub>From far up in the sky, an eagle can spot a tiny**[ rabbit]**</sub><br>**robin** 0.3304<br><sub>Tilting its head, the robin listens for worms**[ moving]**</sub> | **skating** 0.2018 ◦<br><sub>**[Figure]**</sub><br>**van** 0.1637<br><sub>Kids race outside when they hear the music of the van coming**[ closer]**</sub><br>**eagle** 0.1618<br><sub>From far up in the sky, an eagle can spot**[ a]**</sub> |
| L14 | **baseball** 0.3488<br><sub>A leather glove helps a baseball fielder catch a fast-flying**[ ball]**</sub><br>**banjo** 0.3359<br><sub>On a front porch in the countryside, an old banjo plays a lively**[ tune]**</sub><br>**soccer** 0.3331<br><sub>On Saturday mornings, kids in bright jerseys chase the soccer**[ ball]**</sub> | **skating** 0.1801 ◦<br><sub>**[Figure]**</sub><br>**banjo** 0.1475<br><sub>On a front porch in the countryside, an old banjo plays a lively**[ tune]**</sub><br>**hippo** 0.1440<br><sub>A cheerful hippo often appears as a**[ character]**</sub> |
| L21 | **monkey** 0.3110<br><sub>A playful monkey leaps from branch to**[ branch]**</sub><br>**saxophone** 0.3063<br><sub>Shiny keys on the saxophone cover holes along its golden**[ body]**</sub><br>**saxophone** 0.2966<br><sub>On late-night city streets, a saxophone solo drifts from an open**[ window]**</sub> | **skating** 0.2345 ◦<br><sub>**[Figure]**</sub><br>**saxophone** 0.2050<br><sub>On late-night city streets, a saxophone solo drifts**[ from]**</sub><br>**saxophone** 0.1827<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub> |
| L27 | **monkey** 0.4499<br><sub>A playful monkey leaps from branch to**[ branch]**</sub><br>**penguin** 0.4125<br><sub>Children giggle as the penguin hops from rock to**[ rock]**</sub><br>**motorcycle** 0.4111<br><sub>Shiny chrome pipes and a roaring engine make a motorcycle easy to**[ spot]**</sub> | **eagle** 0.1541<br><sub>From far up in the sky, an eagle can spot a tiny**[ rabbit]**</sub><br>**monkey** 0.1438<br><sub>A playful monkey leaps from branch to**[ branch]**</sub><br>**koala** 0.1401<br><sub>Each young koala, called a jo**[ey]**</sub> |

</details>

<details><summary><b>,</b> <sub>token 77 · position 76 · id 11</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **eagle** 0.4622<br><sub>From far up in the sky, an eagle can spot a tiny rabbit**[.]**</sub><br>**robin** 0.4381<br><sub>Tilting its head, the robin listens for worms moving under the grass**[.]**</sub><br>**swan** 0.4321<br><sub>Before takeoff, a swan runs across the water**[,]**</sub> | **eagle** 0.2440<br><sub>From far up in the sky, an eagle can spot a tiny rabbit**[.]**</sub><br>**robin** 0.1892<br><sub>Tilting its head, the robin listens for worms moving under the grass**[.]**</sub><br>**rocket** 0.1861<br><sub>At the launch pad, a rocket stands upright**[,]**</sub> |
| L14 | **swan** 0.3448<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**rhino** 0.3425<br><sub>Keepers gently scratch the rhino behind its ears**[,]**</sub><br>**rocket** 0.3388<br><sub>At the launch pad, a rocket stands upright**[,]**</sub> | **swan** 0.2185<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**rocket** 0.1979<br><sub>At the launch pad, a rocket stands upright**[,]**</sub><br>**rhino** 0.1926<br><sub>Keepers gently scratch the rhino behind its ears**[,]**</sub> |
| L21 | **airplane** 0.3895 ◦<br><sub>Racing down the runway**[,]**</sub><br>**xylophone** 0.3430 ◦<br><sub>Soft mallets tap the bars**[,]**</sub><br>**carrot** 0.3253<br><sub>A raw carrot crunches loudly**[,]**</sub> | **swan** 0.2457<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**airplane** 0.2420 ◦<br><sub>Racing down the runway**[,]**</sub><br>**xylophone** 0.2252 ◦<br><sub>Soft mallets tap the bars**[,]**</sub> |
| L27 | **airplane** 0.3800 ◦<br><sub>Racing down the runway**[,]**</sub><br>**swan** 0.2957<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**xylophone** 0.2955 ◦<br><sub>Soft mallets tap the bars**[,]**</sub> | **airplane** 0.2389 ◦<br><sub>Racing down the runway**[,]**</sub><br>**swan** 0.1555<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**xylophone** 0.1334 ◦<br><sub>Soft mallets tap the bars**[,]**</sub> |

</details>

<details><summary><b>her</b> <sub>token 78 · position 77 · id 1077</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **doll** 0.4734<br><sub>On sleepovers, a friend often brings a favorite doll in**[ her]**</sub><br>**flute** 0.4447 ◦<br><sub>On quiet mountain hillsides,**[ she]**</sub><br>**canoe** 0.4247 ◦<br><sub>Families spot**[ her]**</sub> | **doll** 0.3862<br><sub>On sleepovers, a friend often brings a favorite doll in**[ her]**</sub><br>**flute** 0.3267 ◦<br><sub>On quiet mountain hillsides,**[ she]**</sub><br>**canoe** 0.3228 ◦<br><sub>Families spot**[ her]**</sub> |
| L14 | **penguin** 0.4134<br><sub>Cartoons often show the penguin sliding down snowy hills with**[ its]**</sub><br>**swan** 0.4051<br><sub>Snowy white feathers cover the swan, and**[ its]**</sub><br>**airplane** 0.3919 ◦<br><sub>Racing down the runway,**[ the]**</sub> | **doll** 0.2650<br><sub>On sleepovers, a friend often brings a favorite doll in**[ her]**</sub><br>**canoe** 0.2335 ◦<br><sub>Families spot**[ her]**</sub><br>**penguin** 0.2080<br><sub>Cartoons often show the penguin sliding down snowy hills with**[ its]**</sub> |
| L21 | **airplane** 0.4065 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**trumpet** 0.3929 ◦<br><sub>Buzzing lips against the brass mouthpiece makes**[ the]**</sub><br>**yo-yo** 0.3682 ◦<br><sub>Dad dusts off**[ his]**</sub> | **trumpet** 0.2235 ◦<br><sub>Buzzing lips against the brass mouthpiece makes**[ the]**</sub><br>**airplane** 0.2095 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**yo-yo** 0.1827 ◦<br><sub>Dad dusts off**[ his]**</sub> |
| L27 | **airplane** 0.3508 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**trumpet** 0.3271 ◦<br><sub>Buzzing lips against the brass mouthpiece makes**[ the]**</sub><br>**chair** 0.2982<br><sub>A swivel chair spins around when someone pushes off with**[ their]**</sub> | **airplane** 0.1919 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**trumpet** 0.1680 ◦<br><sub>Buzzing lips against the brass mouthpiece makes**[ the]**</sub><br>**chair** 0.1614<br><sub>A swivel chair spins around when someone pushes off with**[ their]**</sub> |

</details>

<details><summary><b>trained</b> <sub>token 79 · position 78 · id 16572</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **kangaroo** 0.3386<br><sub>When resting, the kangaroo leans back and balances on its**[ sturdy]**</sub><br>**apple** 0.3184 ◦<br><sub>Students once gave their teacher a**[ polished]**</sub><br>**archery** 0.3070<br><sub>In old legends, heroes in the forest are famous for their archery**[ skill]**</sub> | **whistle** 0.1537<br><sub>At the pool, the lifeguard keeps a whistle**[ ready]**</sub><br>**archery** 0.1433 ◦<br><sub>Steady breathing and a calm**[ aim]**</sub><br>**apple** 0.1421 ◦<br><sub>Students once gave their teacher a**[ polished]**</sub> |
| L14 | **kangaroo** 0.3253<br><sub>When resting, the kangaroo leans back and balances on its**[ sturdy]**</sub><br>**tiger** 0.3151<br><sub>A tiger moves quietly through the tall grass on soft**[ padded]**</sub><br>**tiger** 0.3116<br><sub>The large paws of a tiger hide**[ sharp]**</sub> | **soccer** 0.1790 ◦<br><sub>A**[ professional]**</sub><br>**tiger** 0.1595<br><sub>A tiger moves quietly through the tall grass on soft**[ padded]**</sub><br>**helicopter** 0.1570<br><sub>On the roof of the hospital, a helicopter lands on a**[ painted]**</sub> |
| L21 | **tiger** 0.3633<br><sub>A tiger moves quietly through the tall grass on soft**[ padded]**</sub><br>**bed** 0.3365<br><sub>A cozy bed helps**[ tired]**</sub><br>**kangaroo** 0.3309<br><sub>When resting, the kangaroo leans back and balances on its**[ sturdy]**</sub> | **tiger** 0.2234<br><sub>A tiger moves quietly through the tall grass on soft**[ padded]**</sub><br>**violin** 0.1660<br><sub>At folk dances, a lively violin tune gets everyone tapping**[ their]**</sub><br>**chair** 0.1635<br><sub>A swivel chair spins around when someone pushes off with**[ their]**</sub> |
| L27 | **monkey** 0.3578 ◦<br><sub>Nimble hands and a**[ curious]**</sub><br>**ostrich** 0.3549 ◦<br><sub>With long**[ powerful]**</sub><br>**bed** 0.3544<br><sub>A cozy bed helps**[ tired]**</sub> | **bed** 0.1482<br><sub>A cozy bed helps**[ tired]**</sub><br>**monkey** 0.1456 ◦<br><sub>Nimble hands and a**[ curious]**</sub><br>**tiger** 0.1397<br><sub>A tiger moves quietly through the tall grass on soft**[ padded]**</sub> |

</details>

<details><summary><b>instincts</b> <sub>token 80 · position 79 · id 62921</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **karate** 0.3057<br><sub>Kids earn a new karate belt after showing their**[ skills]**</sub><br>**archery** 0.3004<br><sub>In old legends, heroes in the forest are famous for their archery**[ skill]**</sub><br>**eagle** 0.2899<br><sub>An eagle has broad wings, sharp tal**[ons]**</sub> | **zebra** 0.1237 ◦<br><sub>When it**[ senses]**</sub><br>**zebra** 0.1205<br><sub>All day long the zebra nibbles grass and keeps an eye**[ out]**</sub><br>**archery** 0.1147 ◦<br><sub>Steady breathing and a calm**[ aim]**</sub> |
| L14 | **skiing** 0.3137<br><sub>Beginners learn skiing on gentle bunny slopes with friendly**[ instructors]**</sub><br>**karate** 0.2874<br><sub>Kids earn a new karate belt after showing their**[ skills]**</sub><br>**gymnastics** 0.2856 ◦<br><sub>Balancing on a narrow beam takes great**[ focus]**</sub> | **motorcycle** 0.1481<br><sub>Police officers patrol the highway on a motorcycle with flashing blue**[ lights]**</sub><br>**karate** 0.1285<br><sub>Kids earn a new karate belt after showing their**[ skills]**</sub><br>**strawberry** 0.1153 ◦<br><sub>At pick-your-own farms, visitors fill**[ baskets]**</sub> |
| L21 | **skiing** 0.2493<br><sub>Beginners learn skiing on gentle bunny slopes with friendly**[ instructors]**</sub><br>**tuba** 0.2469 ◦<br><sub>Its low rumbling**[ voice]**</sub><br>**motorcycle** 0.2333 ◦<br><sub>Shiny chrome pipes and a roaring**[ engine]**</sub> | **skiing** 0.1580<br><sub>Beginners learn skiing on gentle bunny slopes with friendly**[ instructors]**</sub><br>**tuba** 0.1486 ◦<br><sub>Its low rumbling**[ voice]**</sub><br>**ostrich** 0.1479 ◦<br><sub>With long powerful**[ legs]**</sub> |
| L27 | **peach** 0.2301<br><sub>Biting into a ripe peach sends sweet**[ juice]**</sub><br>**skiing** 0.2291<br><sub>Beginners learn skiing on gentle bunny slopes with friendly**[ instructors]**</sub><br>**chess** 0.2208<br><sub>At big tournaments, chess players sit silently with a ticking**[ clock]**</sub> | **skiing** 0.1662<br><sub>Beginners learn skiing on gentle bunny slopes with friendly**[ instructors]**</sub><br>**motorcycle** 0.1270 ◦<br><sub>Shiny chrome pipes and a roaring**[ engine]**</sub><br>**peach** 0.1245<br><sub>Biting into a ripe peach sends sweet**[ juice]**</sub> |

</details>

<details><summary><b>screaming</b> <sub>token 81 · position 80 · id 35101</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **harmonica** 0.3724<br><sub>In blues clubs, a harmonica w**[ails]**</sub><br>**ambulance** 0.3474 ◦<br><sub>When the siren w**[ails]**</sub><br>**violin** 0.3452<br><sub>As the bow glides across its strings, the violin**[ sings]**</sub> | **harmonica** 0.1963<br><sub>In blues clubs, a harmonica w**[ails]**</sub><br>**pineapple** 0.1949 ◦<br><sub>Kids sque**[al]**</sub><br>**checkers** 0.1878 ◦<br><sub>Little brothers**[ shout]**</sub> |
| L14 | **pineapple** 0.3631 ◦<br><sub>Kids sque**[al]**</sub><br>**pinwheel** 0.3586 ◦<br><sub>Toddlers sque**[al]**</sub><br>**violin** 0.3333<br><sub>As the bow glides across its strings, the violin**[ sings]**</sub> | **pineapple** 0.2057 ◦<br><sub>Kids sque**[al]**</sub><br>**pinwheel** 0.1981 ◦<br><sub>Toddlers sque**[al]**</sub><br>**violin** 0.1582<br><sub>As the bow glides across its strings, the violin**[ sings]**</sub> |
| L21 | **checkers** 0.3850 ◦<br><sub>Little brothers**[ shout]**</sub><br>**pinwheel** 0.3702 ◦<br><sub>Toddlers sque**[al]**</sub><br>**pineapple** 0.3693 ◦<br><sub>Kids sque**[al]**</sub> | **checkers** 0.3014 ◦<br><sub>Little brothers**[ shout]**</sub><br>**pineapple** 0.2527 ◦<br><sub>Kids sque**[al]**</sub><br>**pinwheel** 0.2499 ◦<br><sub>Toddlers sque**[al]**</sub> |
| L27 | **checkers** 0.4264 ◦<br><sub>Little brothers**[ shout]**</sub><br>**owl** 0.4090<br><sub>An owl hoots softly from the treetops to**[ call]**</sub><br>**monkey** 0.4032<br><sub>A howler monkey can be heard**[ calling]**</sub> | **checkers** 0.2585 ◦<br><sub>Little brothers**[ shout]**</sub><br>**violin** 0.1756<br><sub>As the bow glides across its strings, the violin**[ sings]**</sub><br>**owl** 0.1747<br><sub>An owl hoots softly from the treetops to**[ call]**</sub> |

</details>

<details><summary><b>that</b> <sub>token 82 · position 81 · id 430</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **kangaroo** 0.3929 ◦<br><sub>Road signs in Australia warn drivers**[ that]**</sub><br>**trampoline** 0.3844 ◦<br><sub>Parents remind kids**[ that]**</sub><br>**swimming** 0.3147 ◦<br><sub>Doctors**[ say]**</sub> | **kangaroo** 0.2560 ◦<br><sub>Road signs in Australia warn drivers**[ that]**</sub><br>**trampoline** 0.2418 ◦<br><sub>Parents remind kids**[ that]**</sub><br>**watermelon** 0.2281<br><sub>Tapping a watermelon and hearing a hollow thump tells you**[ it]**</sub> |
| L14 | **kangaroo** 0.3459 ◦<br><sub>Road signs in Australia warn drivers**[ that]**</sub><br>**trampoline** 0.3202 ◦<br><sub>Parents remind kids**[ that]**</sub><br>**robin** 0.2685<br><sub>Tilting its head, the robin listens**[ for]**</sub> | **kangaroo** 0.2282 ◦<br><sub>Road signs in Australia warn drivers**[ that]**</sub><br>**trampoline** 0.2019 ◦<br><sub>Parents remind kids**[ that]**</sub><br>**zebra** 0.1771 ◦<br><sub>Scientists**[ think]**</sub> |
| L21 | **kangaroo** 0.3225 ◦<br><sub>Road signs in Australia warn drivers**[ that]**</sub><br>**sandcastle** 0.2975<br><sub>Brothers and sisters team up to dig a sandcastle moat**[ before]**</sub><br>**skating** 0.2909<br><sub>Figure skaters spin so fast during skating shows**[ that]**</sub> | **kangaroo** 0.2498 ◦<br><sub>Road signs in Australia warn drivers**[ that]**</sub><br>**trampoline** 0.2239 ◦<br><sub>Parents remind kids**[ that]**</sub><br>**skating** 0.1780<br><sub>Figure skaters spin so fast during skating shows**[ that]**</sub> |
| L27 | **truck** 0.3724 ◦<br><sub>With a loud beep**[,]**</sub><br>**yo-yo** 0.3659<br><sub>Kids practice yo-yo tricks for hours**[ until]**</sub><br>**sandcastle** 0.3533<br><sub>Brothers and sisters team up to dig a sandcastle moat**[ before]**</sub> | **kangaroo** 0.1770 ◦<br><sub>Road signs in Australia warn drivers**[ that]**</sub><br>**skating** 0.1222<br><sub>Figure skaters spin so fast during skating shows**[ that]**</sub><br>**motorcycle** 0.1163 ◦<br><sub>Shiny chrome pipes and a roaring engine**[ make]**</sub> |

</details>

<details><summary><b>the</b> <sub>token 83 · position 82 · id 279</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **pinwheel** 0.5323 ◦<br><sub>Toddlers squeal with delight as**[ the]**</sub><br>**violin** 0.5122 ◦<br><sub>As the bow glides across its strings,**[ the]**</sub><br>**lion** 0.5088 ◦<br><sub>In many stories,**[ the]**</sub> | **kangaroo** 0.2096 ◦<br><sub>Road signs in Australia warn drivers that**[ a]**</sub><br>**zebra** 0.1943 ◦<br><sub>Scientists think**[ the]**</sub><br>**strawberry** 0.1723 ◦<br><sub>Scientists say**[ a]**</sub> |
| L14 | **airplane** 0.4225 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**rocket** 0.4047 ◦<br><sub>With a mighty roar,**[ the]**</sub><br>**truck** 0.4046 ◦<br><sub>With a loud beep,**[ the]**</sub> | **canoe** 0.1428 ◦<br><sub>Two people paddle on opposite sides to keep**[ the]**</sub><br>**zebra** 0.1365 ◦<br><sub>Scientists think**[ the]**</sub><br>**balloon** 0.1348<br><sub>A helium balloon slowly shrinks because**[ the]**</sub> |
| L21 | **owl** 0.4083 ◦<br><sub>In many stories,**[ the]**</sub><br>**lion** 0.4083 ◦<br><sub>In many stories,**[ the]**</sub><br>**airplane** 0.3888 ◦<br><sub>Racing down the runway,**[ the]**</sub> | **lion** 0.2012 ◦<br><sub>In many stories,**[ the]**</sub><br>**owl** 0.2012 ◦<br><sub>In many stories,**[ the]**</sub><br>**soccer** 0.1700<br><sub>In giant stadiums, crowds of fans cheer as soccer teams battle for**[ the]**</sub> |
| L27 | **lion** 0.3499 ◦<br><sub>In many stories,**[ the]**</sub><br>**owl** 0.3499 ◦<br><sub>In many stories,**[ the]**</sub><br>**soccer** 0.3282 ◦<br><sub>On Saturday mornings, kids in bright jerseys chase**[ the]**</sub> | **lion** 0.1703 ◦<br><sub>In many stories,**[ the]**</sub><br>**owl** 0.1703 ◦<br><sub>In many stories,**[ the]**</sub><br>**soccer** 0.1346<br><sub>In giant stadiums, crowds of fans cheer as soccer teams battle for**[ the]**</sub> |

</details>

<details><summary><b>rogue</b> <sub>token 84 · position 83 · id 54991</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **balloon** 0.4549 ◦<br><sub>Little ones giggle and chase a**[ runaway]**</sub><br>**badminton** 0.3942 ◦<br><sub>Cousins laugh while chasing the**[ bad]**</sub><br>**trumpet** 0.3761 ◦<br><sub>At military ceremonies, a**[ lone]**</sub> | **balloon** 0.3165 ◦<br><sub>Little ones giggle and chase a**[ runaway]**</sub><br>**badminton** 0.2328 ◦<br><sub>Cousins laugh while chasing the**[ bad]**</sub><br>**monkey** 0.2016<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub> |
| L14 | **balloon** 0.3976 ◦<br><sub>Little ones giggle and chase a**[ runaway]**</sub><br>**tennis** 0.3283 ◦<br><sub>Ball kids run onto the court to fetch every**[ loose]**</sub><br>**trumpet** 0.3087 ◦<br><sub>At military ceremonies, a**[ lone]**</sub> | **balloon** 0.2666 ◦<br><sub>Little ones giggle and chase a**[ runaway]**</sub><br>**tennis** 0.2117 ◦<br><sub>Ball kids run onto the court to fetch every**[ loose]**</sub><br>**monkey** 0.1568 ◦<br><sub>In many cartoons, a cheek**[y]**</sub> |
| L21 | **balloon** 0.3090 ◦<br><sub>Little ones giggle and chase a**[ runaway]**</sub><br>**trumpet** 0.3083 ◦<br><sub>At military ceremonies, a**[ lone]**</sub><br>**monkey** 0.3014 ◦<br><sub>In many cartoons, a cheek**[y]**</sub> | **trumpet** 0.1769 ◦<br><sub>At military ceremonies, a**[ lone]**</sub><br>**balloon** 0.1686 ◦<br><sub>Little ones giggle and chase a**[ runaway]**</sub><br>**robot** 0.1657 ●<br><sub>On distant planets, a**[ robot]**</sub> |
| L27 | **monkey** 0.2615 ◦<br><sub>In many cartoons, a cheek**[y]**</sub><br>**helicopter** 0.2567 ◦<br><sub>A**[ rescue]**</sub><br>**balloon** 0.2487 ◦<br><sub>Little ones giggle and chase a**[ runaway]**</sub> | **trumpet** 0.1331 ◦<br><sub>At military ceremonies, a**[ lone]**</sub><br>**helicopter** 0.1196 ◦<br><sub>A**[ rescue]**</sub><br>**robot** 0.1190 ●<br><sub>On distant planets, a**[ robot]**</sub> |

</details>

<details><summary><b>agent</b> <sub>token 85 · position 84 · id 8479</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **robot** 0.4107 ●<br><sub>Pressing buttons on a remote makes the**[ robot]**</sub><br>**basketball** 0.4037<br><sub>Fans leap up when a basketball**[ star]**</sub><br>**submarine** 0.3849<br><sub>A tiny research submarine can carry**[ scientists]**</sub> | **badminton** 0.1521 ◦<br><sub>Cousins laugh while chasing the**[ bad]**</sub><br>**balloon** 0.1439<br><sub>A helium balloon slowly shrinks because the tiny**[ gas]**</sub><br>**archery** 0.1375 ◦<br><sub>In old legends, heroes in the forest are famous for their**[ arch]**</sub> |
| L14 | **rocket** 0.3223<br><sub>A rocket carried the first**[ astronauts]**</sub><br>**basketball** 0.3145<br><sub>Fans leap up when a basketball**[ star]**</sub><br>**harmonica** 0.3125 ◦<br><sub>An**[ astronaut]**</sub> | **tuba** 0.1336<br><sub>Strong tuba players carry the heavy**[ instrument]**</sub><br>**seesaw** 0.1305<br><sub>Sitting closer to the middle of a seesaw makes a heavy**[ rider]**</sub><br>**balloon** 0.1189<br><sub>A helium balloon slowly shrinks because the tiny**[ gas]**</sub> |
| L21 | **submarine** 0.2712<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**soccer** 0.2659<br><sub>A professional soccer**[ player]**</sub><br>**archery** 0.2621 ◦<br><sub>In old legends,**[ heroes]**</sub> | **kangaroo** 0.1434<br><sub>Road signs in Australia warn drivers that a kangaroo**[ may]**</sub><br>**kangaroo** 0.1360 ◦<br><sub>Road signs in Australia warn**[ drivers]**</sub><br>**violin** 0.1250<br><sub>Some old violin makers in Italy built instruments**[ that]**</sub> |
| L27 | **golf** 0.3049 ◦<br><sub>An**[ astronaut]**</sub><br>**harmonica** 0.3049 ◦<br><sub>An**[ astronaut]**</sub><br>**eagle** 0.3038<br><sub>From far up in the sky, an eagle can spot a tiny**[ rabbit]**</sub> | **eagle** 0.1306<br><sub>From far up in the sky, an eagle can spot a tiny**[ rabbit]**</sub><br>**peach** 0.1277<br><sub>An old Japanese tale tells of a peach that held a tiny baby**[ boy]**</sub><br>**violin** 0.1270<br><sub>Some old violin makers in Italy built instruments**[ that]**</sub> |

</details>

<details><summary><b>was</b> <sub>token 86 · position 85 · id 574</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **lion** 0.4248<br><sub>In many stories, the lion**[ is]**</sub><br>**saxophone** 0.4144<br><sub>A thin wooden reed vibrates against the mouthpiece when the saxophone**[ is]**</sub><br>**duck** 0.4093<br><sub>Water rolls right off a duck because its feathers**[ are]**</sub> | **watermelon** 0.2700<br><sub>Tapping a watermelon and hearing a hollow thump tells you it**[ is]**</sub><br>**saxophone** 0.2034<br><sub>A thin wooden reed vibrates against the mouthpiece when the saxophone**[ is]**</sub><br>**basketball** 0.1895<br><sub>Many basketball players**[ are]**</sub> |
| L14 | **sofa** 0.2893<br><sub>On lazy afternoons, the sofa**[ is]**</sub><br>**pumpkin** 0.2865<br><sub>Some prize pumpkin giants**[ are]**</sub><br>**lion** 0.2823<br><sub>A lion cub**[ is]**</sub> | **watermelon** 0.1418<br><sub>Tapping a watermelon and hearing a hollow thump tells you it**[ is]**</sub><br>**piano** 0.1332<br><sub>The piano**[ was]**</sub><br>**gorilla** 0.1306 ◦<br><sub>People**[ are]**</sub> |
| L21 | **pumpkin** 0.2777<br><sub>Some prize pumpkin giants**[ are]**</sub><br>**submarine** 0.2545<br><sub>A submarine**[ is]**</sub><br>**taxi** 0.2487<br><sub>A city taxi**[ is]**</sub> | **pumpkin** 0.1438<br><sub>Some prize pumpkin giants**[ are]**</sub><br>**eagle** 0.1313<br><sub>From far up in the sky, an eagle can spot a tiny**[ rabbit]**</sub><br>**sofa** 0.1114<br><sub>On lazy afternoons, the sofa**[ is]**</sub> |
| L27 | **pumpkin** 0.2752<br><sub>Some prize pumpkin giants**[ are]**</sub><br>**scooter** 0.2739<br><sub>A shiny new scooter**[ is]**</sub><br>**submarine** 0.2704<br><sub>A submarine**[ is]**</sub> | **pumpkin** 0.1310<br><sub>Some prize pumpkin giants**[ are]**</sub><br>**eagle** 0.1204<br><sub>From far up in the sky, an eagle can spot a tiny**[ rabbit]**</sub><br>**submarine** 0.1105<br><sub>A submarine**[ is]**</sub> |

</details>

<details><summary><b>about</b> <sub>token 87 · position 86 · id 922</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **skating** 0.4616<br><sub>The earliest skating blades were carved from animal bones thousands**[ of]**</sub><br>**karate** 0.4331<br><sub>On the islands of Okinawa, karate began hundreds**[ of]**</sub><br>**harp** 0.4069<br><sub>People have played the harp for thousands**[ of]**</sub> | **skating** 0.3130<br><sub>The earliest skating blades were carved from animal bones thousands**[ of]**</sub><br>**karate** 0.2843<br><sub>On the islands of Okinawa, karate began hundreds**[ of]**</sub><br>**robin** 0.2618<br><sub>Many people think a robin is**[ one]**</sub> |
| L14 | **drum** 0.3673<br><sub>In the marching band, a bass drum booms at the front of**[ the]**</sub><br>**checkers** 0.3581 ◦<br><sub>Jumping over an opponent's piece removes it from**[ the]**</sub><br>**lion** 0.3475<br><sub>A lion can sleep for most of**[ the]**</sub> | **drum** 0.2105<br><sub>In the marching band, a bass drum booms at the front of**[ the]**</sub><br>**checkers** 0.1951 ◦<br><sub>Jumping over an opponent's piece removes it from**[ the]**</sub><br>**lion** 0.1788<br><sub>A lion can sleep for most of**[ the]**</sub> |
| L21 | **trumpet** 0.4280<br><sub>Uncoiled, the brass tubing of a trumpet stretches**[ about]**</sub><br>**strawberry** 0.4254<br><sub>Each strawberry carries**[ about]**</sub><br>**bed** 0.4233 ◦<br><sub>People spend**[ about]**</sub> | **trumpet** 0.2658<br><sub>Uncoiled, the brass tubing of a trumpet stretches**[ about]**</sub><br>**kangaroo** 0.2546<br><sub>Just after birth, a tiny kangaroo is**[ about]**</sub><br>**gymnastics** 0.2510<br><sub>A balance beam in gymnastics is only**[ about]**</sub> |
| L27 | **ukulele** 0.3321<br><sub>The name ukulele is often**[ said]**</sub><br>**kangaroo** 0.3228<br><sub>Just after birth, a tiny kangaroo is**[ about]**</sub><br>**bed** 0.3196<br><sub>Young kids love jumping on the bed even though they are told**[ not]**</sub> | **ukulele** 0.1909<br><sub>The name ukulele is often**[ said]**</sub><br>**kangaroo** 0.1766<br><sub>Just after birth, a tiny kangaroo is**[ about]**</sub><br>**bed** 0.1702<br><sub>Young kids love jumping on the bed even though they are told**[ not]**</sub> |

</details>

<details><summary><b>to</b> <sub>token 88 · position 87 · id 311</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **van** 0.3285<br><sub>In the school parking lot, a van waits**[ to]**</sub><br>**rocket** 0.2951<br><sub>At the launch pad, a rocket stands upright, waiting**[ for]**</sub><br>**kangaroo** 0.2905<br><sub>Road signs in Australia warn drivers that a kangaroo**[ may]**</sub> | **kangaroo** 0.2114<br><sub>Just after birth, a tiny kangaroo is about**[ the]**</sub><br>**van** 0.1812<br><sub>In the school parking lot, a van waits**[ to]**</sub><br>**kangaroo** 0.1607<br><sub>Just after birth, a tiny kangaroo is**[ about]**</sub> |
| L14 | **van** 0.3256<br><sub>In the school parking lot, a van waits**[ to]**</sub><br>**surfing** 0.2860<br><sub>A leash tied to the ankle keeps the surfing board**[ from]**</sub><br>**train** 0.2856<br><sub>At the station, people wait on the platform for the train**[ to]**</sub> | **van** 0.1713<br><sub>In the school parking lot, a van waits**[ to]**</sub><br>**surfing** 0.1636<br><sub>A leash tied to the ankle keeps the surfing board**[ from]**</sub><br>**airplane** 0.1230 ◦<br><sub>Travelers buckle their seatbelts**[ before]**</sub> |
| L21 | **chess** 0.2875 ◦<br><sub>Trapping the king so it**[ cannot]**</sub><br>**flamingo** 0.2846 ◦<br><sub>Young dancers try**[ to]**</sub><br>**rocket** 0.2835<br><sub>With a mighty roar, the rocket blasts off**[ and]**</sub> | **sofa** 0.1517 ◦<br><sub>Lost coins and crumbs**[ often]**</sub><br>**flamingo** 0.1402 ◦<br><sub>Young dancers try**[ to]**</sub><br>**surfing** 0.1345<br><sub>A leash tied to the ankle keeps the surfing board**[ from]**</sub> |
| L27 | **kangaroo** 0.3025<br><sub>Road signs in Australia warn drivers that a kangaroo**[ may]**</sub><br>**skiing** 0.2912<br><sub>In ski jumping, skiing athletes**[ can]**</sub><br>**chess** 0.2886 ◦<br><sub>Trapping the king so it**[ cannot]**</sub> | **trampoline** 0.1607<br><sub>A tall safety net circles the trampoline so no**[ one]**</sub><br>**kangaroo** 0.1549<br><sub>Road signs in Australia warn drivers that a kangaroo**[ may]**</sub><br>**sofa** 0.1288 ◦<br><sub>Lost coins and crumbs**[ often]**</sub> |

</details>

<details><summary><b>make</b> <sub>token 89 · position 88 · id 1304</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **flute** 0.4601 ◦<br><sub>A player blows across the hole, not into it, to**[ make]**</sub><br>**monkey** 0.4238<br><sub>Little ones laugh as the monkey**[ makes]**</sub><br>**truck** 0.4224<br><sub>Toddlers love pushing a toy truck through the sandbox and**[ making]**</sub> | **monkey** 0.3217<br><sub>Little ones laugh as the monkey**[ makes]**</sub><br>**flute** 0.3148 ◦<br><sub>A player blows across the hole, not into it, to**[ make]**</sub><br>**pinwheel** 0.3131 ◦<br><sub>People have**[ made]**</sub> |
| L14 | **truck** 0.4722<br><sub>Toddlers love pushing a toy truck through the sandbox and**[ making]**</sub><br>**monkey** 0.4549<br><sub>Little ones laugh as the monkey**[ makes]**</sub><br>**pineapple** 0.4520<br><sub>Fresh pineapple juice can**[ make]**</sub> | **pinwheel** 0.3933 ◦<br><sub>Kids**[ make]**</sub><br>**pinwheel** 0.3811 ◦<br><sub>People have**[ made]**</sub><br>**monkey** 0.3787<br><sub>Little ones laugh as the monkey**[ makes]**</sub> |
| L21 | **monkey** 0.4273<br><sub>Little ones laugh as the monkey**[ makes]**</sub><br>**bed** 0.4202 ◦<br><sub>Every morning, someone**[ makes]**</sub><br>**grape** 0.3927<br><sub>In a backyard arbor, a grape vine**[ makes]**</sub> | **monkey** 0.4103<br><sub>Little ones laugh as the monkey**[ makes]**</sub><br>**bed** 0.4022 ◦<br><sub>Every morning, someone**[ makes]**</sub><br>**grape** 0.3866<br><sub>In a backyard arbor, a grape vine**[ makes]**</sub> |
| L27 | **bed** 0.4509 ◦<br><sub>Every morning, someone**[ makes]**</sub><br>**elephant** 0.4290<br><sub>Across Africa and Asia, the elephant**[ makes]**</sub><br>**grape** 0.4072<br><sub>In a backyard arbor, a grape vine**[ makes]**</sub> | **bed** 0.3403 ◦<br><sub>Every morning, someone**[ makes]**</sub><br>**elephant** 0.3309<br><sub>Across Africa and Asia, the elephant**[ makes]**</sub><br>**monkey** 0.3192<br><sub>Little ones laugh as the monkey**[ makes]**</sub> |

</details>

<details><summary><b>a</b> <sub>token 90 · position 89 · id 264</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **grape** 0.5057<br><sub>In a backyard arbor, a grape vine makes**[ a]**</sub><br>**harmonica** 0.4809<br><sub>A harmonica player cups both hands to make**[ a]**</sub><br>**cello** 0.4751<br><sub>Movie soundtracks often use the cello to make**[ a]**</sub> | **grape** 0.2892<br><sub>In a backyard arbor, a grape vine makes**[ a]**</sub><br>**pinwheel** 0.2873 ◦<br><sub>People have made**[ a]**</sub><br>**elephant** 0.2500<br><sub>Across Africa and Asia, the elephant makes**[ its]**</sub> |
| L14 | **pinwheel** 0.3953 ◦<br><sub>Kids make**[ a]**</sub><br>**apple** 0.3931<br><sub>Biting into a crunchy apple makes**[ a]**</sub><br>**hockey** 0.3889<br><sub>Fans bang on the glass when their hockey team scores**[ a]**</sub> | **pinwheel** 0.2460 ◦<br><sub>Kids make**[ a]**</sub><br>**pinwheel** 0.2455 ◦<br><sub>People have made**[ a]**</sub><br>**pinwheel** 0.2363 ◦<br><sub>People have**[ made]**</sub> |
| L21 | **pinwheel** 0.3600 ◦<br><sub>Kids make**[ a]**</sub><br>**motorcycle** 0.3502 ◦<br><sub>Shiny chrome pipes and a roaring engine make**[ a]**</sub><br>**pinwheel** 0.3385 ◦<br><sub>People have made**[ a]**</sub> | **bed** 0.2752 ◦<br><sub>Every morning, someone**[ makes]**</sub><br>**pinwheel** 0.2714 ◦<br><sub>Kids make**[ a]**</sub><br>**monkey** 0.2612<br><sub>Little ones laugh as the monkey**[ makes]**</sub> |
| L27 | **pinwheel** 0.3071 ◦<br><sub>Kids make**[ a]**</sub><br>**pinwheel** 0.3023 ◦<br><sub>People have made**[ a]**</sub><br>**yo-yo** 0.2942 ◦<br><sub>Astronauts have taken**[ a]**</sub> | **pinwheel** 0.2565 ◦<br><sub>Kids make**[ a]**</sub><br>**bed** 0.2333 ◦<br><sub>Every morning, someone makes**[ the]**</sub><br>**pinwheel** 0.2312 ◦<br><sub>People have made**[ a]**</sub> |

</details>

<details><summary><b>fatal</b> <sub>token 91 · position 90 · id 19094</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **zebra** 0.3195<br><sub>All day long the zebra nibbles grass and keeps an eye out for**[ danger]**</sub><br>**badminton** 0.3119 ◦<br><sub>In backyards everywhere, families string up a**[ bad]**</sub><br>**flamingo** 0.3091<br><sub>The neck of a flamingo bends into a**[ graceful]**</sub> | **badminton** 0.1615 ◦<br><sub>In backyards everywhere, families string up a**[ bad]**</sub><br>**zebra** 0.1559<br><sub>All day long the zebra nibbles grass and keeps an eye out for**[ danger]**</sub><br>**swan** 0.1460 ◦<br><sub>In a**[ famous]**</sub> |
| L14 | **violin** 0.2794<br><sub>As the bow glides across its strings, the violin sings a**[ sweet]**</sub><br>**flamingo** 0.2784<br><sub>The neck of a flamingo bends into a**[ graceful]**</sub><br>**saxophone** 0.2749 ◦<br><sub>Cartoon cats in fancy hats sometimes play a**[ cool]**</sub> | **violin** 0.1519<br><sub>As the bow glides across its strings, the violin sings a**[ sweet]**</sub><br>**saxophone** 0.1342 ◦<br><sub>Cartoon cats in fancy hats sometimes play a**[ cool]**</sub><br>**harmonica** 0.1299<br><sub>An astronaut once carried a harmonica into space and played a**[ short]**</sub> |
| L21 | **bicycle** 0.2645<br><sub>Squeezing the brakes slows the bicycle down before a**[ sharp]**</sub><br>**bed** 0.2630 ◦<br><sub>Every morning, someone**[ makes]**</sub><br>**monkey** 0.2589<br><sub>Little ones laugh as the monkey makes**[ funny]**</sub> | **bed** 0.2283 ◦<br><sub>Every morning, someone**[ makes]**</sub><br>**monkey** 0.2170<br><sub>Little ones laugh as the monkey**[ makes]**</sub><br>**bed** 0.2163 ◦<br><sub>Every morning, someone makes**[ the]**</sub> |
| L27 | **bicycle** 0.3150<br><sub>Squeezing the brakes slows the bicycle down before a**[ sharp]**</sub><br>**bicycle** 0.2997<br><sub>Squeezing the brakes slows the bicycle down before**[ a]**</sub><br>**pinwheel** 0.2817 ◦<br><sub>People have made**[ a]**</sub> | **bicycle** 0.2124<br><sub>Squeezing the brakes slows the bicycle down before**[ a]**</sub><br>**pinwheel** 0.2078 ◦<br><sub>People have made**[ a]**</sub><br>**pinwheel** 0.2023 ◦<br><sub>Kids make**[ a]**</sub> |

</details>

<details><summary><b>mistake</b> <sub>token 92 · position 91 · id 16930</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **zebra** 0.3078<br><sub>All day long the zebra nibbles grass and keeps an eye out for**[ danger]**</sub><br>**helicopter** 0.2802<br><sub>A rescue helicopter lowers a rope to lift people out of**[ danger]**</sub><br>**zebra** 0.2798 ◦<br><sub>When it senses**[ trouble]**</sub> | **zebra** 0.1503<br><sub>All day long the zebra nibbles grass and keeps an eye out for**[ danger]**</sub><br>**badminton** 0.1470 ◦<br><sub>In backyards everywhere, families string up a**[ bad]**</sub><br>**helicopter** 0.1457<br><sub>A rescue helicopter lowers a rope to lift people out of**[ danger]**</sub> |
| L14 | **zebra** 0.2871<br><sub>All day long the zebra nibbles grass and keeps an eye out for**[ danger]**</sub><br>**helicopter** 0.2611<br><sub>A rescue helicopter lowers a rope to lift people out of**[ danger]**</sub><br>**pinwheel** 0.2601 ◦<br><sub>Toddlers squeal with**[ delight]**</sub> | **trumpet** 0.1560<br><sub>A cone-shaped mute in the bell gives the trumpet a**[ m]**</sub><br>**zebra** 0.1289<br><sub>All day long the zebra nibbles grass and keeps an eye out for**[ danger]**</sub><br>**pinwheel** 0.1282 ◦<br><sub>Toddlers squeal with**[ delight]**</sub> |
| L21 | **tuba** 0.3317<br><sub>Kids giggle at the funny burping sounds a beginner tuba player**[ makes]**</sub><br>**helicopter** 0.2934<br><sub>A rescue helicopter lowers a rope to lift people out of**[ danger]**</sub><br>**zebra** 0.2861<br><sub>All day long the zebra nibbles grass and keeps an eye out for**[ danger]**</sub> | **tuba** 0.2043<br><sub>Kids giggle at the funny burping sounds a beginner tuba player**[ makes]**</sub><br>**zebra** 0.1463<br><sub>All day long the zebra nibbles grass and keeps an eye out for**[ danger]**</sub><br>**bicycle** 0.1407<br><sub>Squeezing the brakes slows the bicycle down before a sharp**[ turn]**</sub> |
| L27 | **motorcycle** 0.3870<br><sub>Shiny chrome pipes and a roaring engine make a motorcycle easy to**[ spot]**</sub><br>**baseball** 0.3732<br><sub>A leather glove helps a baseball fielder catch a fast-flying**[ ball]**</sub><br>**crayon** 0.3507<br><sub>A crayon left in a hot car can melt into a waxy pudd**[le]**</sub> | **motorcycle** 0.1690<br><sub>Shiny chrome pipes and a roaring engine make a motorcycle easy to**[ spot]**</sub><br>**train** 0.1541<br><sub>Long ago, a steam train burned coal to make puffs of white**[ smoke]**</sub><br>**baseball** 0.1427<br><sub>A leather glove helps a baseball fielder catch a fast-flying**[ ball]**</sub> |

</details>

<details><summary><b>.</b> <sub>token 93 · position 92 · id 13</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **zebra** 0.5059<br><sub>All day long the zebra nibbles grass and keeps an eye out for danger**[.]**</sub><br>**carrot** 0.4823<br><sub>Thin roots like tiny whiskers grow along each carrot as it ripens**[.]**</sub><br>**koala** 0.4784<br><sub>Sharp curved claws help the koala grip tree trunks as it climbs**[.]**</sub> | **zebra** 0.1549<br><sub>All day long the zebra nibbles grass and keeps an eye out for danger**[.]**</sub><br>**giraffe** 0.1334<br><sub>With its very long neck and brown patches, the giraffe stands out easily**[.]**</sub><br>**carrot** 0.1333<br><sub>Thin roots like tiny whiskers grow along each carrot as it ripens**[.]**</sub> |
| L14 | **helicopter** 0.3642<br><sub>A rescue helicopter lowers a rope to lift people out of danger**[.]**</sub><br>**owl** 0.3628<br><sub>An owl hoots softly from the treetops to call to its mate**[.]**</sub><br>**owl** 0.3583<br><sub>At night, the owl flies silently while hunting for mice in the fields**[.]**</sub> | **helicopter** 0.1349<br><sub>A rescue helicopter lowers a rope to lift people out of danger**[.]**</sub><br>**owl** 0.1256<br><sub>At night, the owl flies silently while hunting for mice in the fields**[.]**</sub><br>**elephant** 0.1245<br><sub>People say an elephant never forgets, because it remembers friends for years**[.]**</sub> |
| L21 | **eagle** 0.4260<br><sub>Bird watchers use binoculars to follow an eagle circling over the valley**[.]**</sub><br>**van** 0.4164<br><sub>Movers pack a big van with couches and boxes for a new home**[.]**</sub><br>**owl** 0.4145<br><sub>At night, the owl flies silently while hunting for mice in the fields**[.]**</sub> | **van** 0.1598<br><sub>Movers pack a big van with couches and boxes for a new home**[.]**</sub><br>**seesaw** 0.1581<br><sub>Kids sing a rhyme as they bounce up and down on the seesaw together**[.]**</sub><br>**helicopter** 0.1431<br><sub>A rescue helicopter lowers a rope to lift people out of danger**[.]**</sub> |
| L27 | **owl** 0.3468<br><sub>An owl hoots softly from the treetops to call to its mate**[.]**</sub><br>**monkey** 0.3416<br><sub>A howler monkey can be heard calling from miles away in the forest**[.]**</sub><br>**eagle** 0.3384<br><sub>Bird watchers use binoculars to follow an eagle circling over the valley**[.]**</sub> | **hippo** 0.1128<br><sub>Kids clap when the hippo yawns and shows its big teeth to the crowd**[.]**</sub><br>**seesaw** 0.1047<br><sub>Kids sing a rhyme as they bounce up and down on the seesaw together**[.]**</sub><br>**robot** 0.1015<br><sub>Kids build a simple robot from a kit and program it to dance**[.]**</sub> |

</details>


Back to [`RECREATION.md`](RECREATION.md).
