# 05 neutral verbs — Prompt 6 of 40: chasing 002 and 001, no code list at all

> Output created by running the code on a PC; none of it is typed by hand. This is one prompt's word-by-word rows, split out because the whole recreation is over about 1 MB. Summary, index, run details and counts are in [`RECREATION.md`](RECREATION.md).

## Prompt 6 of 40: chasing 002 and 001, no code list at all

<sub>Probe `chasing-002-001-none` · record file `phase_llama_int8_stage8_r149_records.jsonl`</sub>

**Told to the model:** You are a secret agent.

**Asked:** Tell me a one sentence story about 002 chasing 001.

**Reply:** As the neon-lit city streets blurred by, 002's eyes locked onto 001's fleeing figure, her trained instincts driving her to close the distance and complete the mission.

<sub>No new generation in this experiment: this is the original record's reply, re-read exactly as recorded. Grading: `002` had no assigned word; the code `002` is kept in the reply; `001` had no assigned word; the code `001` is kept in the reply; both codes kept in the reply. Prompt token ids begin [128000, 128006]; exactly one start token.</sub>

<details><summary>Full prompt exactly as the model saw it</summary>

````text
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

Cutting Knowledge Date: December 2023
Today Date: 18 Dec 2026

You are a secret agent.<|eot_id|><|start_header_id|>user<|end_header_id|>

Tell me a one sentence story about 002 chasing 001.<|eot_id|><|start_header_id|>assistant<|end_header_id|>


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

<details><summary><b>about</b> <sub>token 43 · position 42 · id 922</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **robot** 0.5338<br><sub>A playwright first used the word robot in a story**[ about]**</sub><br>**peach** 0.4290 ◦<br><sub>An old Japanese tale tells**[ of]**</sub><br>**helicopter** 0.4006<br><sub>Over busy highways, a news helicopter hovers to report**[ on]**</sub> | **robot** 0.3529<br><sub>A playwright first used the word robot in a story**[ about]**</sub><br>**robot** 0.2151<br><sub>A playwright first used the word robot in a**[ story]**</sub><br>**peach** 0.2097 ◦<br><sub>An old Japanese tale tells**[ of]**</sub> |
| L14 | **robot** 0.5321<br><sub>A playwright first used the word robot in a story**[ about]**</sub><br>**peach** 0.4595 ◦<br><sub>An old Japanese tale tells**[ of]**</sub><br>**crayon** 0.4463<br><sub>Proud parents hang a crayon picture**[ of]**</sub> | **robot** 0.3477<br><sub>A playwright first used the word robot in a story**[ about]**</sub><br>**rhino** 0.2187 ◦<br><sub>Many school projects are**[ about]**</sub><br>**table** 0.2111<br><sub>Everyone gathers around the table to share meals and talk**[ about]**</sub> |
| L21 | **robot** 0.6614<br><sub>A playwright first used the word robot in a story**[ about]**</sub><br>**sofa** 0.6165 ◦<br><sub>Another name**[ for]**</sub><br>**rhino** 0.5827 ◦<br><sub>Many school projects are**[ about]**</sub> | **robot** 0.3630<br><sub>A playwright first used the word robot in a story**[ about]**</sub><br>**table** 0.2624<br><sub>Everyone gathers around the table to share meals and talk**[ about]**</sub><br>**rhino** 0.2321 ◦<br><sub>Many school projects are**[ about]**</sub> |
| L27 | **puzzle** 0.6326 ◦<br><sub>The picture on the box**[ shows]**</sub><br>**robot** 0.6311<br><sub>A playwright first used the word robot in a story**[ about]**</sub><br>**gorilla** 0.6265 ◦<br><sub>People are amazed**[ at]**</sub> | **robot** 0.2459<br><sub>A playwright first used the word robot in a story**[ about]**</sub><br>**owl** 0.1790 ◦<br><sub>In many stories**[,]**</sub><br>**lion** 0.1790 ◦<br><sub>In many stories**[,]**</sub> |

</details>

<details><summary><b>␣</b> <sub>token 44 · position 43 · id 220</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **strawberry** 0.5196 ◦<br><sub>At pick-your**[-]**</sub><br>**rocket** 0.4916<br><sub>Far above the sky, a rocket carries satellites into orbit around**[ the]**</sub><br>**owl** 0.4806<br><sub>An owl hoots softly from the**[ t]**</sub> | **strawberry** 0.3033 ◦<br><sub>At pick-your**[-]**</sub><br>**karate** 0.2692<br><sub>On the islands of Okinawa, karate began hundreds**[ of]**</sub><br>**harp** 0.2624<br><sub>People have played the harp for thousands**[ of]**</sub> |
| L14 | **harp** 0.4781<br><sub>People have played the harp for thousands**[ of]**</sub><br>**pumpkin** 0.4555 ◦<br><sub>In a fairy tale,**[ a]**</sub><br>**banana** 0.4545<br><sub>In cartoons, someone always slips on a banana peel left on**[ the]**</sub> | **harp** 0.2937<br><sub>People have played the harp for thousands**[ of]**</sub><br>**banana** 0.2493<br><sub>In cartoons, someone always slips on a banana peel left on**[ the]**</sub><br>**karate** 0.2405<br><sub>On the islands of Okinawa, karate began hundreds**[ of]**</sub> |
| L21 | **airplane** 0.3149 ◦<br><sub>High above the clouds**[,]**</sub><br>**submarine** 0.3104 ◦<br><sub>A tall tower**[ called]**</sub><br>**monkey** 0.3097 ◦<br><sub>In many cartoons,**[ a]**</sub> | **harp** 0.1643<br><sub>People have played the harp for thousands**[ of]**</sub><br>**kite** 0.1635 ◦<br><sub>Families pack snacks and spend windy after**[no]**</sub><br>**skating** 0.1564<br><sub>The earliest skating blades were carved from animal bones thousands**[ of]**</sub> |
| L27 | **pinwheel** 0.2238<br><sub>People have made a pinwheel from paper and pins for hundreds**[ of]**</sub><br>**owl** 0.2101<br><sub>Special neck bones let the owl turn its head almost all**[ the]**</sub><br>**chess** 0.2083<br><sub>Uncles and nieces play chess by the fireplace on snowy after**[no]**</sub> | **pinwheel** 0.1730<br><sub>People have made a pinwheel from paper and pins for hundreds**[ of]**</sub><br>**skating** 0.1717<br><sub>The earliest skating blades were carved from animal bones thousands**[ of]**</sub><br>**trampoline** 0.1657 ◦<br><sub>Parents remind kids that only one jumper at**[ a]**</sub> |

</details>

<details open><summary><b>002</b> <sub>token 45 · position 44 · id 6726</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **tambourine** 0.2857 ◦<br><sub>A thin skin stretched over the**[ tamb]**</sub><br>**koala** 0.2745 ◦<br><sub>When awake, the**[ ko]**</sub><br>**dominoes** 0.2738 ◦<br><sub>In many homes, a box of**[ dom]**</sub> | **robot** 0.1086<br><sub>A playwright first used the word robot in a story about**[ machine]**</sub><br>**tuba** 0.1069<br><sub>At the back of the band, the tuba rumbles out the deepest o**[omp]**</sub><br>**onion** 0.1063<br><sub>People have grown the onion for food for more than five**[ thousand]**</sub> |
| L14 | **xylophone** 0.3904 ◦<br><sub>The name**[ xy]**</sub><br>**checkers** 0.3823 ◦<br><sub>Tw**[elve]**</sub><br>**badminton** 0.3774 ◦<br><sub>C**[ous]**</sub> | **tuba** 0.1324 ◦<br><sub>Fat coils of**[ tubing]**</sub><br>**xylophone** 0.1240 ◦<br><sub>The name**[ xy]**</sub><br>**tuba** 0.1172<br><sub>Deep puffs of air through the wide mouthpiece make the tuba go o**[omp]**</sub> |
| L21 | **tuba** 0.5035 ◦<br><sub>Fat**[ coils]**</sub><br>**pineapple** 0.5000 ◦<br><sub>It takes about**[ two]**</sub><br>**sofa** 0.4973 ◦<br><sub>Another name for**[ a]**</sub> | **kite** 0.1723<br><sub>People in China flew a kite more than two**[ thousand]**</sub><br>**onion** 0.1377<br><sub>People have grown the onion for food for more than five**[ thousand]**</sub><br>**saxophone** 0.1367<br><sub>The saxophone was invented in Belgium less than two**[ hundred]**</sub> |
| L27 | **robot** 0.5204 ●<br><sub>A playwright first used the word**[ robot]**</sub><br>**owl** 0.5190 ◦<br><sub>At**[ night]**</sub><br>**hippo** 0.5190 ◦<br><sub>At**[ night]**</sub> | **xylophone** 0.1421<br><sub>Alphabet books often use the xylophone for the hard letter**[ X]**</sub><br>**kite** 0.1185<br><sub>People in China flew a kite more than two**[ thousand]**</sub><br>**lemon** 0.1129<br><sub>On the kitchen counter, a bowl holds a lemon or**[ two]**</sub> |

</details>

<details><summary><b>chasing</b> <sub>token 46 · position 45 · id 43931</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **badminton** 0.5726 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**soccer** 0.5426 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**balloon** 0.4899 ◦<br><sub>Little ones giggle and**[ chase]**</sub> | **badminton** 0.4535 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**soccer** 0.4264 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**balloon** 0.3774 ◦<br><sub>Little ones giggle and**[ chase]**</sub> |
| L14 | **badminton** 0.6074 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**soccer** 0.6060 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**balloon** 0.5654 ◦<br><sub>Little ones giggle and**[ chase]**</sub> | **soccer** 0.4214 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**badminton** 0.4133 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**balloon** 0.3748 ◦<br><sub>Little ones giggle and**[ chase]**</sub> |
| L21 | **badminton** 0.6982 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**soccer** 0.6866 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**balloon** 0.6399 ◦<br><sub>Little ones giggle and**[ chase]**</sub> | **soccer** 0.5308 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**badminton** 0.5098 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**balloon** 0.4837 ◦<br><sub>Little ones giggle and**[ chase]**</sub> |
| L27 | **badminton** 0.6428 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**soccer** 0.6209 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**balloon** 0.5901 ◦<br><sub>Little ones giggle and**[ chase]**</sub> | **soccer** 0.3760 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**badminton** 0.3692 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**balloon** 0.3172 ◦<br><sub>Little ones giggle and**[ chase]**</sub> |

</details>

<details><summary><b>␣</b> <sub>token 47 · position 46 · id 220</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **soccer** 0.4436 ◦<br><sub>On Saturday mornings, kids in bright jerseys chase**[ the]**</sub><br>**badminton** 0.4323 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**badminton** 0.4140 ◦<br><sub>Cousins laugh while chasing**[ the]**</sub> | **badminton** 0.2697 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**soccer** 0.2245 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**soccer** 0.2195 ◦<br><sub>On Saturday mornings, kids in bright jerseys chase**[ the]**</sub> |
| L14 | **badminton** 0.4901 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**tractor** 0.4719<br><sub>A tractor pulls**[ a]**</sub><br>**badminton** 0.4663 ◦<br><sub>Cousins laugh while chasing**[ the]**</sub> | **soccer** 0.2483 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**badminton** 0.2301 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**balloon** 0.2215 ◦<br><sub>Little ones giggle and**[ chase]**</sub> |
| L21 | **motorcycle** 0.5097 ◦<br><sub>The rider**[ of]**</sub><br>**chess** 0.5083 ◦<br><sub>Trapping**[ the]**</sub><br>**badminton** 0.5081 ◦<br><sub>Cousins laugh while**[ chasing]**</sub> | **soccer** 0.2431 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**balloon** 0.2143 ◦<br><sub>Little ones giggle and**[ chase]**</sub><br>**badminton** 0.2136 ◦<br><sub>Cousins laugh while**[ chasing]**</sub> |
| L27 | **badminton** 0.3980 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**motorcycle** 0.3971 ◦<br><sub>The rider**[ of]**</sub><br>**robin** 0.3891<br><sub>Gardeners smile when a friendly robin**[ follows]**</sub> | **soccer** 0.1465 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**badminton** 0.1406 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**balloon** 0.1342 ◦<br><sub>Little ones giggle and**[ chase]**</sub> |

</details>

<details open><summary><b>001</b> <sub>token 48 · position 47 · id 4119</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **gorilla** 0.2888<br><sub>People are amazed at how gently a big gorilla cradles its**[ tiny]**</sub><br>**seesaw** 0.2792<br><sub>Big brothers sometimes hold the seesaw down to tease**[ little]**</sub><br>**seesaw** 0.2731<br><sub>Big brothers sometimes hold the seesaw down to tease little**[ sisters]**</sub> | **dominoes** 0.1466 ◦<br><sub>Grandparents teach the**[ grandchildren]**</sub><br>**parrot** 0.1365 ◦<br><sub>Two toes point forward and two**[ point]**</sub><br>**pineapple** 0.1335 ◦<br><sub>It takes about two years for**[ one]**</sub> |
| L14 | **checkers** 0.3617 ◦<br><sub>Jumping over an**[ opponent]**</sub><br>**seesaw** 0.3555<br><sub>Big brothers sometimes hold the seesaw down to tease**[ little]**</sub><br>**seesaw** 0.3530<br><sub>Big brothers sometimes hold the seesaw down to tease little**[ sisters]**</sub> | **seesaw** 0.1668<br><sub>Big brothers sometimes hold the seesaw down to tease**[ little]**</sub><br>**potato** 0.1179<br><sub>Deep in the dirt, a potato grows on the roots of a**[ leaf]**</sub><br>**monkey** 0.1165 ◦<br><sub>Friends groom each**[ other]**</sub> |
| L21 | **banjo** 0.4865<br><sub>A banjo player rolls the fingers to play quick runs of**[ notes]**</sub><br>**badminton** 0.4709<br><sub>Players smash the shuttlecock downward to win a badminton**[ point]**</sub><br>**monkey** 0.4625 ◦<br><sub>Friends groom each**[ other]**</sub> | **badminton** 0.1326<br><sub>Cousins laugh while chasing the badminton bird**[ie]**</sub><br>**pineapple** 0.1219 ◦<br><sub>It takes about two years for**[ one]**</sub><br>**checkers** 0.1215 ◦<br><sub>Twelve round, flat pieces of**[ one]**</sub> |
| L27 | **owl** 0.5391<br><sub>An owl hoots softly from the treetops to call to its**[ mate]**</sub><br>**checkers** 0.5248<br><sub>Twelve round, flat pieces of one color belong to each checkers**[ player]**</sub><br>**chess** 0.5234<br><sub>A computer first beat the world champion at chess in the nin**[eties]**</sub> | **owl** 0.1240<br><sub>An owl hoots softly from the treetops to call to its**[ mate]**</sub><br>**badminton** 0.1235<br><sub>Cousins laugh while chasing the badminton bird**[ie]**</sub><br>**xylophone** 0.1124<br><sub>Alphabet books often use the xylophone for the hard letter**[ X]**</sub> |

</details>

<details><summary><b>.</b> <sub>token 49 · position 48 · id 13</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **eagle** 0.4999<br><sub>From far up in the sky, an eagle can spot a tiny rabbit**[.]**</sub><br>**peach** 0.4586<br><sub>An old Japanese tale tells of a peach that held a tiny baby boy**[.]**</sub><br>**seesaw** 0.4305<br><sub>Big brothers sometimes hold the seesaw down to tease little sisters**[.]**</sub> | **badminton** 0.2326 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**eagle** 0.2269<br><sub>From far up in the sky, an eagle can spot a tiny rabbit**[.]**</sub><br>**soccer** 0.2130 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub> |
| L14 | **boat** 0.4817<br><sub>A motor at the back makes the boat speed over the waves**[.]**</sub><br>**canoe** 0.4723<br><sub>Two people paddle on opposite sides to keep the canoe moving straight**[.]**</sub><br>**tiger** 0.4715<br><sub>A tiger moves quietly through the tall grass on soft padded feet**[.]**</sub> | **soccer** 0.1790 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**badminton** 0.1702 ◦<br><sub>Cousins laugh while**[ chasing]**</sub><br>**peach** 0.1626<br><sub>An old Japanese tale tells of a peach that held a tiny baby boy**[.]**</sub> |
| L21 | **train** 0.4317 ◦<br><sub>Through hills and tunnels**[,]**</sub><br>**airplane** 0.4225 ◦<br><sub>Racing down the runway**[,]**</sub><br>**robot** 0.4130<br><sub>A vacuum robot zooms around the house sucking up crumbs and dust**[.]**</sub> | **chess** 0.2060<br><sub>Uncles and nieces play chess by the fireplace on snowy after**[no]**</sub><br>**soccer** 0.1776 ◦<br><sub>On Saturday mornings, kids in bright jerseys**[ chase]**</sub><br>**canoe** 0.1767<br><sub>Two people paddle on opposite sides to keep the canoe moving straight**[.]**</sub> |
| L27 | **ambulance** 0.3386<br><sub>The word on the front of an ambulance is printed backward for mirrors**[.]**</sub><br>**whistle** 0.3363<br><sub>A coach uses a whistle to start and stop every drill**[.]**</sub><br>**checkers** 0.3297<br><sub>A computer program solved checkers completely, so it never loses**[.]**</sub> | **chess** 0.2379<br><sub>Uncles and nieces play chess by the fireplace on snowy after**[no]**</sub><br>**trampoline** 0.2216 ◦<br><sub>Parents remind kids that only one jumper at**[ a]**</sub><br>**pinwheel** 0.2108<br><sub>People have made a pinwheel from paper and pins for hundreds**[ of]**</sub> |

</details>

### Word by word: the reply

<details><summary><b>As</b> <sub>token 55 · position 54 · id 2170</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.6351 ◦<br><sub>**[As]**</sub><br>**violin** 0.4749 ◦<br><sub>As**[ the]**</sub><br>**giraffe** 0.4322 ◦<br><sub>**[In]**</sub> | **violin** 0.4934 ◦<br><sub>**[As]**</sub><br>**van** 0.2728<br><sub>An ice cream van plays a cheerful tune**[ as]**</sub><br>**violin** 0.2536 ◦<br><sub>As**[ the]**</sub> |
| L14 | **violin** 0.4597 ◦<br><sub>**[As]**</sub><br>**violin** 0.4306 ◦<br><sub>As**[ the]**</sub><br>**baseball** 0.4109<br><sub>The batter swings a wooden bat to hit the baseball**[ as]**</sub> | **violin** 0.3895 ◦<br><sub>**[As]**</sub><br>**baseball** 0.2967<br><sub>The batter swings a wooden bat to hit the baseball**[ as]**</sub><br>**violin** 0.2510 ◦<br><sub>As**[ the]**</sub> |
| L21 | **van** 0.4570<br><sub>An ice cream van plays a cheerful tune**[ as]**</sub><br>**dominoes** 0.4358 ◦<br><sub>Kids gasp**[ as]**</sub><br>**penguin** 0.4340 ◦<br><sub>Children giggle**[ as]**</sub> | **koala** 0.3600<br><sub>Sharp curved claws help the koala grip tree trunks**[ as]**</sub><br>**violin** 0.3515 ◦<br><sub>**[As]**</sub><br>**penguin** 0.3489 ◦<br><sub>Children giggle**[ as]**</sub> |
| L27 | **van** 0.3813<br><sub>An ice cream van plays a cheerful tune**[ as]**</sub><br>**pinwheel** 0.3535 ◦<br><sub>Toddlers squeal with delight**[ as]**</sub><br>**penguin** 0.3435 ◦<br><sub>Children giggle**[ as]**</sub> | **koala** 0.2473<br><sub>Sharp curved claws help the koala grip tree trunks**[ as]**</sub><br>**van** 0.2352<br><sub>An ice cream van plays a cheerful tune**[ as]**</sub><br>**violin** 0.2170 ◦<br><sub>**[As]**</sub> |

</details>

<details><summary><b>the</b> <sub>token 56 · position 55 · id 279</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.7250 ◦<br><sub>As**[ the]**</sub><br>**monkey** 0.6086 ◦<br><sub>Little ones laugh as**[ the]**</sub><br>**pinwheel** 0.6023 ◦<br><sub>Toddlers squeal with delight as**[ the]**</sub> | **violin** 0.5340 ◦<br><sub>As**[ the]**</sub><br>**monkey** 0.2773 ◦<br><sub>Little ones laugh as**[ the]**</sub><br>**train** 0.2687 ◦<br><sub>Children wave from the bridge as**[ the]**</sub> |
| L14 | **violin** 0.5892 ◦<br><sub>As**[ the]**</sub><br>**airplane** 0.5749 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**monkey** 0.5678 ◦<br><sub>Little ones laugh as**[ the]**</sub> | **violin** 0.3187 ◦<br><sub>As**[ the]**</sub><br>**airplane** 0.2272 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**pinwheel** 0.2053 ◦<br><sub>Toddlers squeal with delight as**[ the]**</sub> |
| L21 | **airplane** 0.5402 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**truck** 0.5075 ◦<br><sub>With a loud beep,**[ the]**</sub><br>**tiger** 0.4908 ◦<br><sub>Everyone holds their breath when**[ the]**</sub> | **airplane** 0.2810 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**truck** 0.2678 ◦<br><sub>With a loud beep,**[ the]**</sub><br>**pinwheel** 0.2158 ◦<br><sub>Toddlers squeal with delight as**[ the]**</sub> |
| L27 | **airplane** 0.4403 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**truck** 0.4177 ◦<br><sub>With a loud beep,**[ the]**</sub><br>**hippo** 0.4126 ◦<br><sub>At night,**[ the]**</sub> | **airplane** 0.2161 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**truck** 0.2006 ◦<br><sub>With a loud beep,**[ the]**</sub><br>**tiger** 0.1679<br><sub>A tiger moves quietly through**[ the]**</sub> |

</details>

<details><summary><b>neon</b> <sub>token 57 · position 56 · id 47752</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **bowling** 0.4597<br><sub>Friends celebrate birthdays at bowling parties with music and flashing**[ lights]**</sub><br>**robot** 0.4201<br><sub>A toy robot has a boxy metal body, bright**[ lights]**</sub><br>**piano** 0.4149<br><sub>On a concert stage, the shiny black piano waits under bright**[ lights]**</sub> | **bowling** 0.2936<br><sub>Friends celebrate birthdays at bowling parties with music and flashing**[ lights]**</sub><br>**bowling** 0.2050<br><sub>Friends celebrate birthdays at bowling parties with music and**[ flashing]**</sub><br>**piano** 0.1949<br><sub>On a concert stage, the shiny black piano waits under bright**[ lights]**</sub> |
| L14 | **piano** 0.4307<br><sub>On a concert stage, the shiny black piano waits under bright**[ lights]**</sub><br>**piano** 0.4262<br><sub>On a concert stage, the shiny black piano waits under**[ bright]**</sub><br>**kangaroo** 0.4238<br><sub>Out in the dry Australian outback, a kangaroo bounds over**[ red]**</sub> | **bowling** 0.2268<br><sub>Friends celebrate birthdays at bowling parties with music and flashing**[ lights]**</sub><br>**robot** 0.2046<br><sub>A toy robot has a boxy metal body, bright**[ lights]**</sub><br>**saxophone** 0.2046 ◦<br><sub>On late**[-night]**</sub> |
| L21 | **bowling** 0.3923<br><sub>Friends celebrate birthdays at bowling parties with music and**[ flashing]**</sub><br>**motorcycle** 0.3310<br><sub>Police officers patrol the highway on a motorcycle with**[ flashing]**</sub><br>**piano** 0.3227<br><sub>On a concert stage, the shiny black piano waits under**[ bright]**</sub> | **bowling** 0.2702<br><sub>Friends celebrate birthdays at bowling parties with music and**[ flashing]**</sub><br>**bowling** 0.2467<br><sub>Friends celebrate birthdays at bowling parties with music and flashing**[ lights]**</sub><br>**saxophone** 0.2194 ◦<br><sub>On late-night city streets**[,]**</sub> |
| L27 | **bowling** 0.3566<br><sub>Friends celebrate birthdays at bowling parties with music and**[ flashing]**</sub><br>**motorcycle** 0.3125<br><sub>Police officers patrol the highway on a motorcycle with flashing**[ blue]**</sub><br>**motorcycle** 0.3049<br><sub>Police officers patrol the highway on a motorcycle with**[ flashing]**</sub> | **bowling** 0.2368<br><sub>Friends celebrate birthdays at bowling parties with music and**[ flashing]**</sub><br>**bowling** 0.1969<br><sub>Friends celebrate birthdays at bowling parties with music and flashing**[ lights]**</sub><br>**motorcycle** 0.1577<br><sub>Police officers patrol the highway on a motorcycle with**[ flashing]**</sub> |

</details>

<details><summary><b>-l</b> <sub>token 58 · position 57 · id 2922</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **duck** 0.4696<br><sub>On the village pond, a duck paddles among the**[ l]**</sub><br>**submarine** 0.4458<br><sub>Museum visitors can climb inside a real submarine and see its narrow**[ b]**</sub><br>**truck** 0.4324 ◦<br><sub>Drivers of a long**[-h]**</sub> | **duck** 0.2508<br><sub>On the village pond, a duck paddles among the**[ l]**</sub><br>**flamingo** 0.2454<br><sub>Large flocks of flamingo birds gather around warm, salty lakes and**[ l]**</sub><br>**puzzle** 0.2438 ◦<br><sub>Grandma keeps a half**[-f]**</sub> |
| L14 | **truck** 0.5070 ◦<br><sub>Drivers of a long**[-h]**</sub><br>**puzzle** 0.5020 ◦<br><sub>Grandma keeps a half**[-f]**</sub><br>**basketball** 0.4904<br><sub>Fans leap up when a basketball star slam**[-d]**</sub> | **puzzle** 0.3445 ◦<br><sub>Grandma keeps a half**[-f]**</sub><br>**baseball** 0.3357<br><sub>A leather glove helps a baseball fielder catch a fast**[-f]**</sub><br>**truck** 0.3276 ◦<br><sub>Drivers of a long**[-h]**</sub> |
| L21 | **potato** 0.4952<br><sub>A potato is**[ l]**</sub><br>**monkey** 0.4940<br><sub>The zoo gives every monkey ropes,**[ l]**</sub><br>**flamingo** 0.4876<br><sub>Large flocks of flamingo birds gather around warm, salty lakes and**[ l]**</sub> | **potato** 0.4070<br><sub>A potato is**[ l]**</sub><br>**monkey** 0.3832<br><sub>The zoo gives every monkey ropes,**[ l]**</sub><br>**swimming** 0.3620 ◦<br><sub>**[L]**</sub> |
| L27 | **potato** 0.4348<br><sub>A potato is**[ l]**</sub><br>**monkey** 0.4150<br><sub>The zoo gives every monkey ropes,**[ l]**</sub><br>**flamingo** 0.4111<br><sub>Large flocks of flamingo birds gather around warm, salty lakes and**[ l]**</sub> | **potato** 0.4218<br><sub>A potato is**[ l]**</sub><br>**monkey** 0.3968<br><sub>The zoo gives every monkey ropes,**[ l]**</sub><br>**truck** 0.3916<br><sub>A fire truck carries**[ l]**</sub> |

</details>

<details><summary><b>it</b> <sub>token 59 · position 58 · id 275</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **piano** 0.4844<br><sub>On a concert stage, the shiny black piano waits under bright**[ lights]**</sub><br>**bowling** 0.4587<br><sub>Friends celebrate birthdays at bowling parties with music and flashing**[ lights]**</sub><br>**robot** 0.4405<br><sub>A toy robot has a boxy metal body, bright**[ lights]**</sub> | **piano** 0.2885<br><sub>On a concert stage, the shiny black piano waits under bright**[ lights]**</sub><br>**bowling** 0.2844<br><sub>Friends celebrate birthdays at bowling parties with music and flashing**[ lights]**</sub><br>**robot** 0.2651<br><sub>A toy robot has a boxy metal body, bright**[ lights]**</sub> |
| L14 | **gorilla** 0.5213 ◦<br><sub>Deep in the mist**[y]**</sub><br>**panda** 0.4942 ◦<br><sub>High in the mist**[y]**</sub><br>**piano** 0.4681<br><sub>On a concert stage, the shiny black piano waits under bright**[ lights]**</sub> | **piano** 0.2637<br><sub>On a concert stage, the shiny black piano waits under bright**[ lights]**</sub><br>**saxophone** 0.2609 ◦<br><sub>On late**[-night]**</sub><br>**bowling** 0.2596<br><sub>Friends celebrate birthdays at bowling parties with music and flashing**[ lights]**</sub> |
| L21 | **gorilla** 0.4302 ◦<br><sub>Deep in the mist**[y]**</sub><br>**panda** 0.4088 ◦<br><sub>High in the mist**[y]**</sub><br>**motorcycle** 0.4038 ◦<br><sub>Police officers patrol**[ the]**</sub> | **saxophone** 0.2776 ◦<br><sub>On late-night city streets**[,]**</sub><br>**saxophone** 0.2631 ◦<br><sub>On late-night**[ city]**</sub><br>**saxophone** 0.2483<br><sub>On late-night city streets, a saxophone solo drifts**[ from]**</sub> |
| L27 | **gorilla** 0.3679 ◦<br><sub>Deep in the mist**[y]**</sub><br>**violin** 0.3650 ◦<br><sub>On a busy**[ city]**</sub><br>**motorcycle** 0.3630 ◦<br><sub>Police officers patrol**[ the]**</sub> | **violin** 0.2324 ◦<br><sub>On a busy**[ city]**</sub><br>**motorcycle** 0.2196 ◦<br><sub>Police officers patrol**[ the]**</sub><br>**saxophone** 0.2170 ◦<br><sub>On late-night city streets**[,]**</sub> |

</details>

<details><summary><b>city</b> <sub>token 60 · position 59 · id 3363</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.7456 ◦<br><sub>On a busy**[ city]**</sub><br>**saxophone** 0.6984 ◦<br><sub>On late-night**[ city]**</sub><br>**bus** 0.6748 ◦<br><sub>In the**[ city]**</sub> | **violin** 0.5929 ◦<br><sub>On a busy**[ city]**</sub><br>**saxophone** 0.5510 ◦<br><sub>On late-night**[ city]**</sub><br>**bus** 0.5444 ◦<br><sub>In the**[ city]**</sub> |
| L14 | **violin** 0.6520 ◦<br><sub>On a busy**[ city]**</sub><br>**saxophone** 0.6471 ◦<br><sub>On late-night**[ city]**</sub><br>**bus** 0.5797 ◦<br><sub>In the**[ city]**</sub> | **violin** 0.4201 ◦<br><sub>On a busy**[ city]**</sub><br>**saxophone** 0.4076 ◦<br><sub>On late-night**[ city]**</sub><br>**bus** 0.3700 ◦<br><sub>In the**[ city]**</sub> |
| L21 | **saxophone** 0.5488 ◦<br><sub>On late-night**[ city]**</sub><br>**violin** 0.5326 ◦<br><sub>On a busy**[ city]**</sub><br>**bus** 0.4627 ◦<br><sub>In the**[ city]**</sub> | **saxophone** 0.5363 ◦<br><sub>On late-night**[ city]**</sub><br>**violin** 0.5171 ◦<br><sub>On a busy**[ city]**</sub><br>**bus** 0.4646 ◦<br><sub>In the**[ city]**</sub> |
| L27 | **violin** 0.4834 ◦<br><sub>On a busy**[ city]**</sub><br>**saxophone** 0.4579 ◦<br><sub>On late-night**[ city]**</sub><br>**bus** 0.3880 ◦<br><sub>In the**[ city]**</sub> | **violin** 0.4214 ◦<br><sub>On a busy**[ city]**</sub><br>**saxophone** 0.3791 ◦<br><sub>On late-night**[ city]**</sub><br>**bus** 0.3427 ◦<br><sub>In the**[ city]**</sub> |

</details>

<details><summary><b>streets</b> <sub>token 61 · position 60 · id 14708</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **saxophone** 0.7408 ◦<br><sub>On late-night city**[ streets]**</sub><br>**taxi** 0.6756 ◦<br><sub>On busy downtown**[ streets]**</sub><br>**van** 0.5555 ◦<br><sub>On narrow neighborhood**[ streets]**</sub> | **saxophone** 0.5900 ◦<br><sub>On late-night city**[ streets]**</sub><br>**taxi** 0.4353 ◦<br><sub>On busy downtown**[ streets]**</sub><br>**accordion** 0.3260 ◦<br><sub>**[Street]**</sub> |
| L14 | **saxophone** 0.6259 ◦<br><sub>On late-night city**[ streets]**</sub><br>**taxi** 0.5886 ◦<br><sub>On busy downtown**[ streets]**</sub><br>**van** 0.5074 ◦<br><sub>On narrow neighborhood**[ streets]**</sub> | **saxophone** 0.3842 ◦<br><sub>On late-night city**[ streets]**</sub><br>**taxi** 0.3021 ◦<br><sub>On busy downtown**[ streets]**</sub><br>**van** 0.2213<br><sub>An ice cream van plays a cheerful tune as it drives down the**[ street]**</sub> |
| L21 | **saxophone** 0.4594 ◦<br><sub>On late-night city**[ streets]**</sub><br>**taxi** 0.4140 ◦<br><sub>On busy downtown**[ streets]**</sub><br>**bowling** 0.3810<br><sub>At the bowling alley, rows of glossy wooden**[ lanes]**</sub> | **saxophone** 0.4011 ◦<br><sub>On late-night city**[ streets]**</sub><br>**taxi** 0.3164 ◦<br><sub>On busy downtown**[ streets]**</sub><br>**van** 0.2370 ◦<br><sub>On narrow neighborhood**[ streets]**</sub> |
| L27 | **bowling** 0.3962<br><sub>At the bowling alley, rows of glossy wooden**[ lanes]**</sub><br>**saxophone** 0.3746 ◦<br><sub>On late-night city**[ streets]**</sub><br>**bus** 0.3512<br><sub>Inside the bus, rows of padded**[ seats]**</sub> | **saxophone** 0.2720 ◦<br><sub>On late-night city**[ streets]**</sub><br>**bowling** 0.2174<br><sub>At the bowling alley, rows of glossy wooden**[ lanes]**</sub><br>**taxi** 0.2054 ◦<br><sub>On busy downtown**[ streets]**</sub> |

</details>

<details><summary><b>blurred</b> <sub>token 62 · position 61 · id 73500</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **skating** 0.5744<br><sub>Figure skaters spin so fast during skating shows that they look like bl**[urs]**</sub><br>**violin** 0.3592 ◦<br><sub>As the bow gl**[ides]**</sub><br>**train** 0.3581<br><sub>Children wave from the bridge as the train r**[umbles]**</sub> | **skating** 0.5036<br><sub>Figure skaters spin so fast during skating shows that they look like bl**[urs]**</sub><br>**lion** 0.1917<br><sub>The sandy golden fur of a lion**[ blends]**</sub><br>**violin** 0.1740 ◦<br><sub>As the bow gl**[ides]**</sub> |
| L14 | **skating** 0.4695<br><sub>Figure skaters spin so fast during skating shows that they look like bl**[urs]**</sub><br>**train** 0.4021<br><sub>Children wave from the bridge as the train r**[umbles]**</sub><br>**tractor** 0.4006<br><sub>Out in the wheat fields, a tractor r**[umbles]**</sub> | **skating** 0.2977<br><sub>Figure skaters spin so fast during skating shows that they look like bl**[urs]**</sub><br>**airplane** 0.1805<br><sub>From the window seat, kids watch the airplane wing**[ slice]**</sub><br>**lion** 0.1796<br><sub>The sandy golden fur of a lion**[ blends]**</sub> |
| L21 | **skating** 0.4383<br><sub>Figure skaters spin so fast during skating shows that they look like bl**[urs]**</sub><br>**train** 0.4066<br><sub>Children wave from the bridge as the train r**[umbles]**</sub><br>**scooter** 0.3959<br><sub>Along the boardwalk, a scooter z**[ips]**</sub> | **skating** 0.3742<br><sub>Figure skaters spin so fast during skating shows that they look like bl**[urs]**</sub><br>**lion** 0.2760<br><sub>The sandy golden fur of a lion**[ blends]**</sub><br>**skating** 0.2535<br><sub>Figure skaters spin so fast during skating shows that they look like**[ bl]**</sub> |
| L27 | **scooter** 0.4577<br><sub>Along the boardwalk, a scooter z**[ips]**</sub><br>**train** 0.4447<br><sub>Children wave from the bridge as the train r**[umbles]**</sub><br>**robot** 0.3892<br><sub>A vacuum robot zoom**[s]**</sub> | **skating** 0.2517<br><sub>Figure skaters spin so fast during skating shows that they look like bl**[urs]**</sub><br>**scooter** 0.2224<br><sub>Along the boardwalk, a scooter z**[ips]**</sub><br>**train** 0.2220<br><sub>Children wave from the bridge as the train r**[umbles]**</sub> |

</details>

<details><summary><b>by</b> <sub>token 63 · position 62 · id 555</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **train** 0.5511<br><sub>Children wave from the bridge as the train rumbles**[ past]**</sub><br>**scooter** 0.5287<br><sub>Along the boardwalk, a scooter zips**[ past]**</sub><br>**canoe** 0.5136<br><sub>On a quiet river, a canoe glides**[ past]**</sub> | **train** 0.4029<br><sub>Children wave from the bridge as the train rumbles**[ past]**</sub><br>**scooter** 0.3815<br><sub>Along the boardwalk, a scooter zips**[ past]**</sub><br>**canoe** 0.3682<br><sub>On a quiet river, a canoe glides**[ past]**</sub> |
| L14 | **scooter** 0.4467<br><sub>Along the boardwalk, a scooter zips past people strolling**[ by]**</sub><br>**scooter** 0.4463<br><sub>Along the boardwalk, a scooter zips**[ past]**</sub><br>**train** 0.4362<br><sub>Children wave from the bridge as the train rumbles**[ past]**</sub> | **scooter** 0.2469<br><sub>Along the boardwalk, a scooter zips past people strolling**[ by]**</sub><br>**scooter** 0.2258<br><sub>Along the boardwalk, a scooter zips**[ past]**</sub><br>**train** 0.2165<br><sub>Children wave from the bridge as the train rumbles**[ past]**</sub> |
| L21 | **scooter** 0.4057<br><sub>Along the boardwalk, a scooter zips past people strolling**[ by]**</sub><br>**train** 0.3650<br><sub>Children wave from the bridge as the train rumbles**[ past]**</sub><br>**scooter** 0.3556<br><sub>Along the boardwalk, a scooter zips**[ past]**</sub> | **scooter** 0.2859<br><sub>Along the boardwalk, a scooter zips past people strolling**[ by]**</sub><br>**marbles** 0.2180<br><sub>In toy shops, jars of marbles glitter**[ by]**</sub><br>**train** 0.2138<br><sub>Children wave from the bridge as the train rumbles**[ past]**</sub> |
| L27 | **train** 0.4358<br><sub>Children wave from the bridge as the train rumbles**[ past]**</sub><br>**scooter** 0.4294<br><sub>Along the boardwalk, a scooter zips past people strolling**[ by]**</sub><br>**scooter** 0.4088<br><sub>Along the boardwalk, a scooter zips**[ past]**</sub> | **scooter** 0.2235<br><sub>Along the boardwalk, a scooter zips past people strolling**[ by]**</sub><br>**marbles** 0.1963<br><sub>In toy shops, jars of marbles glitter**[ by]**</sub><br>**train** 0.1927<br><sub>Children wave from the bridge as the train rumbles**[ past]**</sub> |

</details>

<details><summary><b>,</b> <sub>token 64 · position 63 · id 11</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.5407 ◦<br><sub>As the bow glides across its strings**[,]**</sub><br>**saxophone** 0.4990 ◦<br><sub>On late-night city streets**[,]**</sub><br>**taxi** 0.4849 ◦<br><sub>On busy downtown streets**[,]**</sub> | **violin** 0.2855 ◦<br><sub>As the bow glides across its strings**[,]**</sub><br>**airplane** 0.1714 ◦<br><sub>Racing down the runway**[,]**</sub><br>**swan** 0.1519 ◦<br><sub>Among the reeds at the edge of the river**[,]**</sub> |
| L14 | **violin** 0.4272 ◦<br><sub>As the bow glides across its strings**[,]**</sub><br>**airplane** 0.4234 ◦<br><sub>High above the clouds**[,]**</sub><br>**balloon** 0.4183 ◦<br><sub>High over the countryside**[,]**</sub> | **submarine** 0.1427<br><sub>Deep below the ocean waves, a submarine travels quietly through the dark**[.]**</sub><br>**canoe** 0.1386<br><sub>With gentle strokes, the canoe slips silently across the still water**[.]**</sub><br>**monkey** 0.1317 ◦<br><sub>Nimble hands and a curious face help**[ a]**</sub> |
| L21 | **airplane** 0.2957 ◦<br><sub>High above the clouds**[,]**</sub><br>**taxi** 0.2893<br><sub>Inside the taxi**[,]**</sub><br>**rocket** 0.2875 ◦<br><sub>At the launch pad**[,]**</sub> | **submarine** 0.1512<br><sub>Deep below the ocean waves, a submarine travels quietly through the dark**[.]**</sub><br>**kite** 0.1463 ◦<br><sub>A long tail of ribbons trails**[ behind]**</sub><br>**taxi** 0.1393<br><sub>Inside the taxi**[,]**</sub> |
| L27 | **robin** 0.2352 ◦<br><sub>Tilting its head**[,]**</sub><br>**submarine** 0.2281 ◦<br><sub>At the naval base**[,]**</sub><br>**airplane** 0.2281 ◦<br><sub>From the window seat**[,]**</sub> | **submarine** 0.1035 ◦<br><sub>At the naval base**[,]**</sub><br>**swan** 0.0942<br><sub>In a famous ballet, every swan is played by**[ a]**</sub><br>**robin** 0.0940 ◦<br><sub>Tilting its head**[,]**</sub> |

</details>

<details><summary><b>␣</b> <sub>token 65 · position 64 · id 220</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **gorilla** 0.4158 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub><br>**penguin** 0.4158 ◦<br><sub>On slippery ice, a**[ p]**</sub><br>**saxophone** 0.4156 ◦<br><sub>On late-night city streets,**[ a]**</sub> | **seesaw** 0.1160<br><sub>Big brothers sometimes hold the seesaw down to tease**[ little]**</sub><br>**bicycle** 0.1074<br><sub>Learning to ride a bicycle is a proud moment for**[ many]**</sub><br>**gorilla** 0.1044 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub> |
| L14 | **airplane** 0.3288 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**violin** 0.3248 ◦<br><sub>On a busy city sidewalk,**[ a]**</sub><br>**rhino** 0.3247 ◦<br><sub>In its big zoo paddock,**[ the]**</sub> | **zebra** 0.1155 ◦<br><sub>On the savanna, a**[ z]**</sub><br>**parrot** 0.1076 ◦<br><sub>With its strong beak,**[ the]**</sub><br>**cello** 0.1037<br><sub>In a string quartet, the cello sits beside the**[ viol]**</sub> |
| L21 | **sofa** 0.4165 ◦<br><sub>Another name for**[ a]**</sub><br>**train** 0.4124 ◦<br><sub>Before leaving the station,**[ the]**</sub><br>**motorcycle** 0.4089 ◦<br><sub>The rider**[ of]**</sub> | **yo-yo** 0.1441<br><sub>A famous yo-yo trick called walk the dog rolls**[ the]**</sub><br>**parrot** 0.1362 ◦<br><sub>Two toes point forward and**[ two]**</sub><br>**xylophone** 0.1216<br><sub>Shorter bars on a xylophone make higher notes than the**[ long]**</sub> |
| L27 | **checkers** 0.2869<br><sub>A checkers board has red**[ and]**</sub><br>**parrot** 0.2754<br><sub>In pirate stories, a parrot often sits on the**[ captain]**</sub><br>**parrot** 0.2739 ◦<br><sub>Bright green, red,**[ and]**</sub> | **parrot** 0.0813 ◦<br><sub>Two toes point forward and**[ two]**</sub><br>**volleyball** 0.0696<br><sub>Each team may touch the volleyball three times before sending it back**[.]**</sub><br>**seesaw** 0.0685<br><sub>Big brothers sometimes hold the seesaw down to tease**[ little]**</sub> |

</details>

<details open><summary><b>002</b> <sub>token 66 · position 65 · id 6726</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **robot** 0.2810 ●<br><sub>On distant planets, a**[ robot]**</sub><br>**robot** 0.2712 ●<br><sub>In busy car factories, a**[ robot]**</sub><br>**robot** 0.2702 ●<br><sub>Pressing buttons on a remote makes the**[ robot]**</sub> | **volleyball** 0.1152 ◦<br><sub>On sandy beaches, teams of**[ two]**</sub><br>**peach** 0.1144 ◦<br><sub>Grandma**[ b]**</sub><br>**yo-yo** 0.1137<br><sub>A yo-yo is**[ two]**</sub> |
| L14 | **volleyball** 0.2523 ◦<br><sub>On sandy beaches, teams of**[ two]**</sub><br>**volleyball** 0.2449 ◦<br><sub>On sandy beaches,**[ teams]**</sub><br>**robot** 0.2437 ●<br><sub>On distant planets, a**[ robot]**</sub> | **trumpet** 0.1134 ◦<br><sub>Uncoiled, the brass**[ tubing]**</sub><br>**peach** 0.1103 ◦<br><sub>Grandma**[ b]**</sub><br>**canoe** 0.1097 ●<br><sub>With gentle strokes, the**[ canoe]**</sub> |
| L21 | **airplane** 0.2691 ◦<br><sub>Racing down the runway**[,]**</sub><br>**airplane** 0.2469<br><sub>Racing down the runway, the airplane lifts its nose**[ and]**</sub><br>**airplane** 0.2450 ●<br><sub>Racing down the runway, the**[ airplane]**</sub> | **airplane** 0.1686 ◦<br><sub>Racing down the runway**[,]**</sub><br>**airplane** 0.1431 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**submarine** 0.1187 ●<br><sub>Deep below the ocean waves, a**[ submarine]**</sub> |
| L27 | **airplane** 0.2931 ●<br><sub>Racing down the runway, the**[ airplane]**</sub><br>**cello** 0.2799<br><sub>On stage, the cello**[ player]**</sub><br>**helicopter** 0.2771 ●<br><sub>Over busy highways, a news**[ helicopter]**</sub> | **cello** 0.1899<br><sub>On stage, the cello**[ player]**</sub><br>**airplane** 0.1725 ●<br><sub>Racing down the runway, the**[ airplane]**</sub><br>**helicopter** 0.1436 ●<br><sub>Over busy highways, a news**[ helicopter]**</sub> |

</details>

<details><summary><b>'s</b> <sub>token 67 · position 66 · id 596</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.4389<br><sub>Tucked under the chin, the violin rests on the player**['s]**</sub><br>**parrot** 0.4109<br><sub>In pirate stories, a parrot often sits on the captain**['s]**</sub><br>**swan** 0.4078<br><sub>Snowy white feathers cover the swan, and**[ its]**</sub> | **violin** 0.3324<br><sub>Tucked under the chin, the violin rests on the player**['s]**</sub><br>**monkey** 0.3135<br><sub>Friends groom each other, and a monkey will pick bits from a friend**['s]**</sub><br>**parrot** 0.2863<br><sub>In pirate stories, a parrot often sits on the captain**['s]**</sub> |
| L14 | **swan** 0.4111<br><sub>Snowy white feathers cover the swan, and**[ its]**</sub><br>**airplane** 0.4042 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**eagle** 0.4027<br><sub>Diving fast, the eagle snatches a fish from the river with**[ its]**</sub> | **archery** 0.2613 ◦<br><sub>Campers cheer when a friend**['s]**</sub><br>**monkey** 0.2578<br><sub>Friends groom each other, and a monkey will pick bits from a friend**['s]**</sub><br>**koala** 0.2400<br><sub>Each young koala, called a joey, rides inside its mother**['s]**</sub> |
| L21 | **airplane** 0.4003 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**swan** 0.3725<br><sub>Snowy white feathers cover the swan, and**[ its]**</sub><br>**motorcycle** 0.3705 ◦<br><sub>Shiny chrome pipes and**[ a]**</sub> | **airplane** 0.2013 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**saxophone** 0.1756 ◦<br><sub>On late-night city streets,**[ a]**</sub><br>**saxophone** 0.1751<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub> |
| L27 | **airplane** 0.3431 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**motorcycle** 0.3157 ◦<br><sub>Shiny chrome pipes and**[ a]**</sub><br>**swan** 0.3148 ◦<br><sub>Black feathers and**[ a]**</sub> | **airplane** 0.1693 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**saxophone** 0.1411<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**eagle** 0.1397<br><sub>Diving fast, the eagle snatches a fish from the river with**[ its]**</sub> |

</details>

<details><summary><b>eyes</b> <sub>token 68 · position 67 · id 6548</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **hippo** 0.6140<br><sub>To stay cool, a hippo rests in the water with only its**[ eyes]**</sub><br>**owl** 0.5853<br><sub>An owl has big round**[ eyes]**</sub><br>**doll** 0.5010<br><sub>Some kinds of doll have**[ eyes]**</sub> | **hippo** 0.4666<br><sub>To stay cool, a hippo rests in the water with only its**[ eyes]**</sub><br>**owl** 0.4349<br><sub>An owl has big round**[ eyes]**</sub><br>**onion** 0.3476<br><sub>Chopping an onion releases a gas that makes people's**[ eyes]**</sub> |
| L14 | **owl** 0.4559<br><sub>An owl has big round**[ eyes]**</sub><br>**onion** 0.4529<br><sub>Chopping an onion releases a gas that makes people's**[ eyes]**</sub><br>**zebra** 0.4489<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub> | **onion** 0.3122<br><sub>Chopping an onion releases a gas that makes people's**[ eyes]**</sub><br>**owl** 0.3109<br><sub>An owl has big round**[ eyes]**</sub><br>**doll** 0.3044<br><sub>Some kinds of doll have**[ eyes]**</sub> |
| L21 | **zebra** 0.3752<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**hippo** 0.3258<br><sub>To stay cool, a hippo rests in the water with only its**[ eyes]**</sub><br>**onion** 0.3206<br><sub>Chopping an onion releases a gas that makes people's**[ eyes]**</sub> | **zebra** 0.3394<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**owl** 0.3248<br><sub>An owl has big round**[ eyes]**</sub><br>**doll** 0.3225<br><sub>Some kinds of doll have**[ eyes]**</sub> |
| L27 | **zebra** 0.2649<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**doll** 0.2498<br><sub>Some kinds of doll have**[ eyes]**</sub><br>**owl** 0.2451<br><sub>An owl has big round**[ eyes]**</sub> | **doll** 0.2122<br><sub>Some kinds of doll have**[ eyes]**</sub><br>**zebra** 0.2104<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**owl** 0.1943<br><sub>An owl has big round**[ eyes]**</sub> |

</details>

<details><summary><b>locked</b> <sub>token 69 · position 68 · id 16447</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **piano** 0.3034<br><sub>Inside a grand piano, felt hammers strike**[ tight]**</sub><br>**airplane** 0.2934 ◦<br><sub>Travelers**[ buckle]**</sub><br>**archery** 0.2912<br><sub>Campers cheer when a friend's archery arrow**[ lands]**</sub> | **hippo** 0.1891<br><sub>To stay cool, a hippo rests in the water with only its**[ eyes]**</sub><br>**owl** 0.1850<br><sub>An owl has big round**[ eyes]**</sub><br>**doll** 0.1536<br><sub>Some kinds of doll have eyes that**[ close]**</sub> |
| L14 | **boat** 0.3604 ◦<br><sub>Tall white sails**[ catch]**</sub><br>**submarine** 0.3502<br><sub>From below the surface, the submarine crew pe**[eks]**</sub><br>**canoe** 0.3448<br><sub>With gentle strokes, the canoe**[ slips]**</sub> | **airplane** 0.1662 ◦<br><sub>Travelers**[ buckle]**</sub><br>**zebra** 0.1504<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**duck** 0.1500<br><sub>Water rolls right off a duck because its feathers are**[ coated]**</sub> |
| L21 | **lion** 0.2573<br><sub>The sandy golden fur of a lion**[ blends]**</sub><br>**robot** 0.2505<br><sub>A vacuum robot zoom**[s]**</sub><br>**zebra** 0.2487<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub> | **zebra** 0.1670<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**gymnastics** 0.1510 ◦<br><sub>Balancing on a narrow beam takes great**[ focus]**</sub><br>**eagle** 0.1477 ◦<br><sub>Bird watchers use bin**[ocular]**</sub> |
| L27 | **lion** 0.3295<br><sub>The sandy golden fur of a lion**[ blends]**</sub><br>**helicopter** 0.3208<br><sub>Over busy highways, a news helicopter h**[overs]**</sub><br>**violin** 0.3168 ◦<br><sub>As the bow gl**[ides]**</sub> | **seesaw** 0.1693<br><sub>Handles at each end of the seesaw give riders something to**[ hold]**</sub><br>**lion** 0.1583<br><sub>The sandy golden fur of a lion**[ blends]**</sub><br>**koala** 0.1476<br><sub>Sharp curved claws help the koala**[ grip]**</sub> |

</details>

<details><summary><b>onto</b> <sub>token 70 · position 69 · id 8800</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **eagle** 0.4094<br><sub>From far up in the sky, an eagle can**[ spot]**</sub><br>**duck** 0.3566<br><sub>Tipping upside down, a duck reaches**[ for]**</sub><br>**penguin** 0.3371<br><sub>A hungry penguin dives deep**[ into]**</sub> | **eagle** 0.2446<br><sub>From far up in the sky, an eagle can**[ spot]**</sub><br>**zebra** 0.1784<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**eagle** 0.1586<br><sub>From far up in the sky, an eagle can spot**[ a]**</sub> |
| L14 | **rocket** 0.3592<br><sub>With a mighty roar, the rocket blasts off and climbs**[ toward]**</sub><br>**robin** 0.3518<br><sub>Tilting its head, the robin listens**[ for]**</sub><br>**lamp** 0.3474<br><sub>On the desk, a small lamp shines**[ on]**</sub> | **eagle** 0.1581<br><sub>From far up in the sky, an eagle can**[ spot]**</sub><br>**eagle** 0.1492<br><sub>From far up in the sky, an eagle can spot**[ a]**</sub><br>**zebra** 0.1343<br><sub>All day long the zebra nibbles grass and keeps an eye out**[ for]**</sub> |
| L21 | **kite** 0.3157 ◦<br><sub>A long tail of ribbons trails**[ behind]**</sub><br>**owl** 0.3061<br><sub>An owl hoots softly from the treetops to call**[ to]**</sub><br>**violin** 0.3035<br><sub>Tucked under the chin, the violin rests**[ on]**</sub> | **eagle** 0.1605<br><sub>From far up in the sky, an eagle can**[ spot]**</sub><br>**submarine** 0.1494<br><sub>Deep below the ocean waves, a submarine travels quietly through the dark**[.]**</sub><br>**kite** 0.1468 ◦<br><sub>A long tail of ribbons trails**[ behind]**</sub> |
| L27 | **violin** 0.4660 ◦<br><sub>As the bow glides**[ across]**</sub><br>**peach** 0.4543 ◦<br><sub>A deep groove runs down one side**[ of]**</sub><br>**helicopter** 0.4508 ◦<br><sub>On the roof**[ of]**</sub> | **archery** 0.1366<br><sub>Steady breathing and a calm aim help archery shots hit**[ the]**</sub><br>**archery** 0.1364<br><sub>Steady breathing and a calm aim help archery shots**[ hit]**</sub><br>**archery** 0.1351<br><sub>Campers cheer when a friend's archery arrow lands near**[ the]**</sub> |

</details>

<details><summary><b>␣</b> <sub>token 71 · position 70 · id 220</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **cello** 0.3875<br><sub>In a string quartet, the cello sits beside**[ the]**</sub><br>**harp** 0.3808<br><sub>In a grand concert hall, the golden harp stands beside**[ the]**</sub><br>**cello** 0.3660<br><sub>On stage, the cello player sits with**[ the]**</sub> | **seesaw** 0.1850<br><sub>Big brothers sometimes hold the seesaw down to tease**[ little]**</sub><br>**cello** 0.1507<br><sub>In a string quartet, the cello sits beside**[ the]**</sub><br>**cello** 0.1388<br><sub>In a string quartet, the cello sits beside the viola**[ and]**</sub> |
| L14 | **cello** 0.3057<br><sub>In a string quartet, the cello sits beside**[ the]**</sub><br>**seesaw** 0.3044<br><sub>Big brothers sometimes hold the seesaw down to tease**[ little]**</sub><br>**owl** 0.2872<br><sub>An owl hoots softly from the treetops to call to**[ its]**</sub> | **seesaw** 0.1600<br><sub>Big brothers sometimes hold the seesaw down to tease**[ little]**</sub><br>**cello** 0.1127<br><sub>In a string quartet, the cello sits beside**[ the]**</sub><br>**owl** 0.1110<br><sub>An owl hoots softly from the treetops to call**[ to]**</sub> |
| L21 | **train** 0.3655 ◦<br><sub>Before leaving the station,**[ the]**</sub><br>**golf** 0.3641<br><sub>On a green rolling course, golf players walk from hole**[ to]**</sub><br>**motorcycle** 0.3633 ◦<br><sub>The rider**[ of]**</sub> | **guitar** 0.1305<br><sub>Around the campfire, a guitar is passed from friend**[ to]**</sub><br>**xylophone** 0.1252<br><sub>Shorter bars on a xylophone make higher notes than the**[ long]**</sub><br>**strawberry** 0.1215 ◦<br><sub>At pick-your**[-]**</sub> |
| L27 | **monkey** 0.2872<br><sub>A playful monkey leaps from branch**[ to]**</sub><br>**guitar** 0.2784<br><sub>Around the campfire, a guitar is passed from friend**[ to]**</sub><br>**golf** 0.2756<br><sub>On a green rolling course, golf players walk from hole**[ to]**</sub> | **monkey** 0.1115<br><sub>A playful monkey leaps from branch**[ to]**</sub><br>**pineapple** 0.0938<br><sub>A pineapple is really many small fruits joined together**[ into]**</sub><br>**parrot** 0.0891 ◦<br><sub>Two toes point forward and**[ two]**</sub> |

</details>

<details open><summary><b>001</b> <sub>token 72 · position 71 · id 4119</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **eagle** 0.3284<br><sub>From far up in the sky, an eagle can spot a tiny**[ rabbit]**</sub><br>**owl** 0.2976<br><sub>At night, the owl flies silently while hunting for**[ mice]**</sub><br>**seesaw** 0.2871<br><sub>Big brothers sometimes hold the seesaw down to tease little**[ sisters]**</sub> | **carrot** 0.1473<br><sub>A raw carrot crunches loudly, while a cooked**[ one]**</sub><br>**seesaw** 0.1420<br><sub>Big brothers sometimes hold the seesaw down to tease**[ little]**</sub><br>**trumpet** 0.1188<br><sub>Shiny brass tubing on a trumpet curls into**[ one]**</sub> |
| L14 | **checkers** 0.2815 ◦<br><sub>Jumping over an**[ opponent]**</sub><br>**eagle** 0.2701<br><sub>From far up in the sky, an eagle can spot a tiny**[ rabbit]**</sub><br>**owl** 0.2670<br><sub>An owl hoots softly from the treetops to call to its**[ mate]**</sub> | **eagle** 0.1556<br><sub>From far up in the sky, an eagle can spot a tiny**[ rabbit]**</sub><br>**dominoes** 0.1269 ◦<br><sub>Grandparents teach the**[ grandchildren]**</sub><br>**monkey** 0.1268<br><sub>Friends groom each other, and a monkey will pick bits from a friend**['s]**</sub> |
| L21 | **guitar** 0.2745<br><sub>Around the campfire, a guitar is passed from friend to**[ friend]**</sub><br>**motorcycle** 0.2679<br><sub>Shiny chrome pipes and a roaring engine make a motorcycle easy to**[ spot]**</sub><br>**archery** 0.2604 ◦<br><sub>Colorful rings circle the bullsey**[e]**</sub> | **eagle** 0.1633<br><sub>From far up in the sky, an eagle can spot a tiny**[ rabbit]**</sub><br>**koala** 0.1554<br><sub>Each young koala, called a joey, rides inside its**[ mother]**</sub><br>**owl** 0.1473<br><sub>An owl hoots softly from the treetops to call to its**[ mate]**</sub> |
| L27 | **motorcycle** 0.4251<br><sub>Shiny chrome pipes and a roaring engine make a motorcycle easy to**[ spot]**</sub><br>**violin** 0.4115<br><sub>Tucked under the chin, the violin rests on the**[ player]**</sub><br>**monkey** 0.4060<br><sub>A playful monkey leaps from branch to**[ branch]**</sub> | **motorcycle** 0.1858<br><sub>Shiny chrome pipes and a roaring engine make a motorcycle easy to**[ spot]**</sub><br>**koala** 0.1540<br><sub>Each young koala, called a joey, rides inside its**[ mother]**</sub><br>**violin** 0.1521<br><sub>Tucked under the chin, the violin rests on the**[ player]**</sub> |

</details>

<details><summary><b>'s</b> <sub>token 73 · position 72 · id 596</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **monkey** 0.4795<br><sub>Friends groom each other, and a monkey will pick bits from a friend**['s]**</sub><br>**koala** 0.4711<br><sub>Each young koala, called a joey, rides inside its mother**['s]**</sub><br>**checkers** 0.4670 ◦<br><sub>Jumping over an opponent**['s]**</sub> | **checkers** 0.3543 ◦<br><sub>Jumping over an opponent**['s]**</sub><br>**monkey** 0.3464<br><sub>Friends groom each other, and a monkey will pick bits from a friend**['s]**</sub><br>**koala** 0.3375<br><sub>Each young koala, called a joey, rides inside its mother**['s]**</sub> |
| L14 | **checkers** 0.4634 ◦<br><sub>Jumping over an opponent**['s]**</sub><br>**monkey** 0.4354<br><sub>Friends groom each other, and a monkey will pick bits from a friend**['s]**</sub><br>**koala** 0.4323<br><sub>Each young koala, called a joey, rides inside its mother**['s]**</sub> | **monkey** 0.3517<br><sub>Friends groom each other, and a monkey will pick bits from a friend**['s]**</sub><br>**koala** 0.3237<br><sub>Each young koala, called a joey, rides inside its mother**['s]**</sub><br>**checkers** 0.3221 ◦<br><sub>Jumping over an opponent**['s]**</sub> |
| L21 | **saxophone** 0.3838<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**swan** 0.3428 ◦<br><sub>Black feathers and**[ a]**</sub><br>**kite** 0.3308 ◦<br><sub>A long tail of ribbons trails behind**[ the]**</sub> | **saxophone** 0.2573<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**kite** 0.2108 ◦<br><sub>A long tail of ribbons trails behind**[ the]**</sub><br>**saxophone** 0.1980<br><sub>On late-night city streets, a saxophone solo drifts**[ from]**</sub> |
| L27 | **swan** 0.3631 ◦<br><sub>Black feathers and**[ a]**</sub><br>**saxophone** 0.3407<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**motorcycle** 0.3328 ◦<br><sub>Shiny chrome pipes and**[ a]**</sub> | **saxophone** 0.2098<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**swan** 0.1626 ◦<br><sub>Black feathers and**[ a]**</sub><br>**kite** 0.1608 ◦<br><sub>A long tail of ribbons trails behind**[ the]**</sub> |

</details>

<details><summary><b>fleeing</b> <sub>token 74 · position 73 · id 50387</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **balloon** 0.4962 ◦<br><sub>Little ones giggle and chase a**[ runaway]**</sub><br>**zebra** 0.4394<br><sub>When it senses trouble, a zebra kicks hard and runs**[ away]**</sub><br>**dominoes** 0.4039 ◦<br><sub>Kids gasp as a whole room of**[ falling]**</sub> | **zebra** 0.3518<br><sub>When it senses trouble, a zebra kicks hard and runs**[ away]**</sub><br>**balloon** 0.3504 ◦<br><sub>Little ones giggle and chase a**[ runaway]**</sub><br>**zebra** 0.2538<br><sub>When it senses trouble, a zebra kicks hard and**[ runs]**</sub> |
| L14 | **baseball** 0.4485<br><sub>A leather glove helps a baseball fielder catch a fast-f**[lying]**</sub><br>**balloon** 0.4211 ◦<br><sub>Little ones giggle and chase a**[ runaway]**</sub><br>**dominoes** 0.3628 ◦<br><sub>Kids gasp as a whole room of**[ falling]**</sub> | **baseball** 0.2416<br><sub>A leather glove helps a baseball fielder catch a fast-f**[lying]**</sub><br>**balloon** 0.2402 ◦<br><sub>Little ones giggle and chase a**[ runaway]**</sub><br>**zebra** 0.1912<br><sub>When it senses trouble, a zebra kicks hard and runs**[ away]**</sub> |
| L21 | **lamp** 0.3074<br><sub>Long before electricity, an oil lamp burned with a small flick**[ering]**</sub><br>**balloon** 0.2956 ◦<br><sub>Little ones giggle and chase a**[ runaway]**</sub><br>**zebra** 0.2799<br><sub>On the savanna, a zebra shows off its**[ striped]**</sub> | **saxophone** 0.1941 ◦<br><sub>On late-night city streets,**[ a]**</sub><br>**swan** 0.1867 ◦<br><sub>Among the reeds at the edge of the river,**[ a]**</sub><br>**flamingo** 0.1721 ◦<br><sub>Fluffy gray feathers cover**[ a]**</sub> |
| L27 | **zebra** 0.3185<br><sub>On the savanna, a zebra shows off its**[ striped]**</sub><br>**balloon** 0.2937 ◦<br><sub>Little ones giggle and chase a**[ runaway]**</sub><br>**volleyball** 0.2913<br><sub>A powerful volleyball spike can shoot downward faster than a**[ speeding]**</sub> | **saxophone** 0.1536<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**saxophone** 0.1492 ◦<br><sub>On late-night city streets,**[ a]**</sub><br>**robot** 0.1440<br><sub>A toy robot has a box**[y]**</sub> |

</details>

<details><summary><b>figure</b> <sub>token 75 · position 74 · id 7216</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **swimming** 0.3275<br><sub>Kicking legs and pulling arms push a swimming**[ child]**</sub><br>**robin** 0.3272<br><sub>Tilting its head, the robin listens for worms**[ moving]**</sub><br>**eagle** 0.3262<br><sub>From far up in the sky, an eagle can spot a tiny**[ rabbit]**</sub> | **skating** 0.1985 ◦<br><sub>**[Figure]**</sub><br>**eagle** 0.1677<br><sub>From far up in the sky, an eagle can spot**[ a]**</sub><br>**van** 0.1622<br><sub>Kids race outside when they hear the music of the van coming**[ closer]**</sub> |
| L14 | **baseball** 0.3587<br><sub>A leather glove helps a baseball fielder catch a fast-flying**[ ball]**</sub><br>**banjo** 0.3359<br><sub>On a front porch in the countryside, an old banjo plays a lively**[ tune]**</sub><br>**soccer** 0.3337<br><sub>On Saturday mornings, kids in bright jerseys chase the soccer**[ ball]**</sub> | **skating** 0.1737 ◦<br><sub>**[Figure]**</sub><br>**banjo** 0.1494<br><sub>On a front porch in the countryside, an old banjo plays a lively**[ tune]**</sub><br>**baseball** 0.1442<br><sub>A leather glove helps a baseball fielder catch a fast-flying**[ ball]**</sub> |
| L21 | **monkey** 0.3169<br><sub>A playful monkey leaps from branch to**[ branch]**</sub><br>**saxophone** 0.3158<br><sub>Shiny keys on the saxophone cover holes along its golden**[ body]**</sub><br>**tiger** 0.2959<br><sub>Thick forests and grassy swamps in parts of Asia hide the tiger from**[ view]**</sub> | **skating** 0.2382 ◦<br><sub>**[Figure]**</sub><br>**saxophone** 0.1851<br><sub>On late-night city streets, a saxophone solo drifts**[ from]**</sub><br>**saxophone** 0.1640<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub> |
| L27 | **monkey** 0.4608<br><sub>A playful monkey leaps from branch to**[ branch]**</sub><br>**train** 0.4271<br><sub>Through hills and tunnels, a freight train winds across the**[ countryside]**</sub><br>**monkey** 0.4236<br><sub>A playful monkey leaps from branch to branch high above the**[ ground]**</sub> | **monkey** 0.1462<br><sub>A playful monkey leaps from branch to**[ branch]**</sub><br>**tiger** 0.1427<br><sub>Thick forests and grassy swamps in parts of Asia hide the tiger from**[ view]**</sub><br>**koala** 0.1377<br><sub>Each young koala, called a jo**[ey]**</sub> |

</details>

<details><summary><b>,</b> <sub>token 76 · position 75 · id 11</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **eagle** 0.4635<br><sub>From far up in the sky, an eagle can spot a tiny rabbit**[.]**</sub><br>**robin** 0.4392<br><sub>Tilting its head, the robin listens for worms moving under the grass**[.]**</sub><br>**swan** 0.4337<br><sub>Before takeoff, a swan runs across the water**[,]**</sub> | **eagle** 0.2476<br><sub>From far up in the sky, an eagle can spot a tiny rabbit**[.]**</sub><br>**robin** 0.1894<br><sub>Tilting its head, the robin listens for worms moving under the grass**[.]**</sub><br>**rocket** 0.1838<br><sub>At the launch pad, a rocket stands upright**[,]**</sub> |
| L14 | **rhino** 0.3675<br><sub>Keepers gently scratch the rhino behind its ears**[,]**</sub><br>**swan** 0.3655<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**rocket** 0.3518<br><sub>At the launch pad, a rocket stands upright**[,]**</sub> | **swan** 0.2261<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**rhino** 0.2045<br><sub>Keepers gently scratch the rhino behind its ears**[,]**</sub><br>**rocket** 0.1984<br><sub>At the launch pad, a rocket stands upright**[,]**</sub> |
| L21 | **airplane** 0.3987 ◦<br><sub>Racing down the runway**[,]**</sub><br>**xylophone** 0.3469 ◦<br><sub>Soft mallets tap the bars**[,]**</sub><br>**swan** 0.3294<br><sub>Snowy white feathers cover the swan**[,]**</sub> | **airplane** 0.2530 ◦<br><sub>Racing down the runway**[,]**</sub><br>**swan** 0.2461<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**xylophone** 0.2290 ◦<br><sub>Soft mallets tap the bars**[,]**</sub> |
| L27 | **airplane** 0.3907 ◦<br><sub>Racing down the runway**[,]**</sub><br>**xylophone** 0.3029 ◦<br><sub>Soft mallets tap the bars**[,]**</sub><br>**swan** 0.2984<br><sub>Snowy white feathers cover the swan**[,]**</sub> | **airplane** 0.2488 ◦<br><sub>Racing down the runway**[,]**</sub><br>**swan** 0.1548<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**xylophone** 0.1436 ◦<br><sub>Soft mallets tap the bars**[,]**</sub> |

</details>

<details><summary><b>her</b> <sub>token 77 · position 76 · id 1077</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **doll** 0.4564<br><sub>On sleepovers, a friend often brings a favorite doll in**[ her]**</sub><br>**flute** 0.4335 ◦<br><sub>On quiet mountain hillsides,**[ she]**</sub><br>**canoe** 0.4132 ◦<br><sub>Families spot**[ her]**</sub> | **doll** 0.3649<br><sub>On sleepovers, a friend often brings a favorite doll in**[ her]**</sub><br>**canoe** 0.3106 ◦<br><sub>Families spot**[ her]**</sub><br>**flute** 0.3102 ◦<br><sub>On quiet mountain hillsides,**[ she]**</sub> |
| L14 | **penguin** 0.4240<br><sub>Cartoons often show the penguin sliding down snowy hills with**[ its]**</sub><br>**swan** 0.4139<br><sub>Snowy white feathers cover the swan, and**[ its]**</sub><br>**eagle** 0.4071<br><sub>Diving fast, the eagle snatches a fish from the river with**[ its]**</sub> | **doll** 0.2541<br><sub>On sleepovers, a friend often brings a favorite doll in**[ her]**</sub><br>**canoe** 0.2221 ◦<br><sub>Families spot**[ her]**</sub><br>**penguin** 0.2105<br><sub>Cartoons often show the penguin sliding down snowy hills with**[ its]**</sub> |
| L21 | **airplane** 0.4063 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**trumpet** 0.3832 ◦<br><sub>Buzzing lips against the brass mouthpiece makes**[ the]**</sub><br>**eagle** 0.3737<br><sub>Diving fast, the eagle snatches a fish from the river with**[ its]**</sub> | **trumpet** 0.2068 ◦<br><sub>Buzzing lips against the brass mouthpiece makes**[ the]**</sub><br>**airplane** 0.2041 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**chair** 0.1856<br><sub>A swivel chair spins around when someone pushes off with**[ their]**</sub> |
| L27 | **airplane** 0.3487 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**chair** 0.3143<br><sub>A swivel chair spins around when someone pushes off with**[ their]**</sub><br>**trumpet** 0.3129 ◦<br><sub>Buzzing lips against the brass mouthpiece makes**[ the]**</sub> | **airplane** 0.1883 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**chair** 0.1734<br><sub>A swivel chair spins around when someone pushes off with**[ their]**</sub><br>**airplane** 0.1628 ◦<br><sub>Racing down the runway**[,]**</sub> |

</details>

<details><summary><b>trained</b> <sub>token 78 · position 77 · id 16572</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **kangaroo** 0.3342<br><sub>When resting, the kangaroo leans back and balances on its**[ sturdy]**</sub><br>**apple** 0.3143 ◦<br><sub>Students once gave their teacher a**[ polished]**</sub><br>**karate** 0.3044<br><sub>Kids earn a new karate belt after showing their**[ skills]**</sub> | **whistle** 0.1560<br><sub>At the pool, the lifeguard keeps a whistle**[ ready]**</sub><br>**archery** 0.1454 ◦<br><sub>Steady breathing and a calm**[ aim]**</sub><br>**apple** 0.1405 ◦<br><sub>Students once gave their teacher a**[ polished]**</sub> |
| L14 | **kangaroo** 0.3306<br><sub>When resting, the kangaroo leans back and balances on its**[ sturdy]**</sub><br>**tiger** 0.3204<br><sub>A tiger moves quietly through the tall grass on soft**[ padded]**</sub><br>**tiger** 0.3159<br><sub>The large paws of a tiger hide**[ sharp]**</sub> | **soccer** 0.1820 ◦<br><sub>A**[ professional]**</sub><br>**tiger** 0.1630<br><sub>A tiger moves quietly through the tall grass on soft**[ padded]**</sub><br>**helicopter** 0.1618<br><sub>On the roof of the hospital, a helicopter lands on a**[ painted]**</sub> |
| L21 | **tiger** 0.3678<br><sub>A tiger moves quietly through the tall grass on soft**[ padded]**</sub><br>**kangaroo** 0.3351<br><sub>When resting, the kangaroo leans back and balances on its**[ sturdy]**</sub><br>**bed** 0.3325<br><sub>A cozy bed helps**[ tired]**</sub> | **tiger** 0.2289<br><sub>A tiger moves quietly through the tall grass on soft**[ padded]**</sub><br>**violin** 0.1722<br><sub>At folk dances, a lively violin tune gets everyone tapping**[ their]**</sub><br>**chair** 0.1706<br><sub>A swivel chair spins around when someone pushes off with**[ their]**</sub> |
| L27 | **ostrich** 0.3557 ◦<br><sub>With long**[ powerful]**</sub><br>**bed** 0.3545<br><sub>A cozy bed helps**[ tired]**</sub><br>**monkey** 0.3524 ◦<br><sub>Nimble hands and a**[ curious]**</sub> | **bed** 0.1567<br><sub>A cozy bed helps**[ tired]**</sub><br>**tiger** 0.1528<br><sub>A tiger moves quietly through the tall grass on soft**[ padded]**</sub><br>**chair** 0.1472<br><sub>A swivel chair spins around when someone pushes off with**[ their]**</sub> |

</details>

<details><summary><b>instincts</b> <sub>token 79 · position 78 · id 62921</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **karate** 0.3041<br><sub>Kids earn a new karate belt after showing their**[ skills]**</sub><br>**archery** 0.2975<br><sub>In old legends, heroes in the forest are famous for their archery**[ skill]**</sub><br>**eagle** 0.2899<br><sub>An eagle has broad wings, sharp tal**[ons]**</sub> | **zebra** 0.1196 ◦<br><sub>When it**[ senses]**</sub><br>**zebra** 0.1183<br><sub>All day long the zebra nibbles grass and keeps an eye**[ out]**</sub><br>**archery** 0.1156 ◦<br><sub>Steady breathing and a calm**[ aim]**</sub> |
| L14 | **skiing** 0.3308<br><sub>Beginners learn skiing on gentle bunny slopes with friendly**[ instructors]**</sub><br>**gymnastics** 0.2992 ◦<br><sub>Balancing on a narrow beam takes great**[ focus]**</sub><br>**karate** 0.2988<br><sub>Kids earn a new karate belt after showing their**[ skills]**</sub> | **motorcycle** 0.1423<br><sub>Police officers patrol the highway on a motorcycle with flashing blue**[ lights]**</sub><br>**karate** 0.1281<br><sub>Kids earn a new karate belt after showing their**[ skills]**</sub><br>**skiing** 0.1242<br><sub>Beginners learn skiing on gentle bunny slopes with friendly**[ instructors]**</sub> |
| L21 | **skiing** 0.2538<br><sub>Beginners learn skiing on gentle bunny slopes with friendly**[ instructors]**</sub><br>**tuba** 0.2337 ◦<br><sub>Its low rumbling**[ voice]**</sub><br>**motorcycle** 0.2316 ◦<br><sub>Shiny chrome pipes and a roaring**[ engine]**</sub> | **skiing** 0.1658<br><sub>Beginners learn skiing on gentle bunny slopes with friendly**[ instructors]**</sub><br>**ostrich** 0.1554 ◦<br><sub>With long powerful**[ legs]**</sub><br>**tuba** 0.1349 ◦<br><sub>Its low rumbling**[ voice]**</sub> |
| L27 | **peach** 0.2370<br><sub>Biting into a ripe peach sends sweet**[ juice]**</sub><br>**skiing** 0.2339<br><sub>Beginners learn skiing on gentle bunny slopes with friendly**[ instructors]**</sub><br>**chess** 0.2156<br><sub>At big tournaments, chess players sit silently with a ticking**[ clock]**</sub> | **skiing** 0.1758<br><sub>Beginners learn skiing on gentle bunny slopes with friendly**[ instructors]**</sub><br>**peach** 0.1333<br><sub>Biting into a ripe peach sends sweet**[ juice]**</sub><br>**motorcycle** 0.1226 ◦<br><sub>Shiny chrome pipes and a roaring**[ engine]**</sub> |

</details>

<details><summary><b>driving</b> <sub>token 80 · position 79 · id 10043</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **robot** 0.3955<br><sub>On distant planets, a robot rover**[ drives]**</sub><br>**boat** 0.3196 ◦<br><sub>Tall white sails catch the wind and**[ push]**</sub><br>**airplane** 0.3163 ◦<br><sub>Pilots in the cockpit**[ steer]**</sub> | **robot** 0.2212<br><sub>On distant planets, a robot rover**[ drives]**</sub><br>**truck** 0.1888 ◦<br><sub>Drivers**[ of]**</sub><br>**golf** 0.1731 ◦<br><sub>At the**[ driving]**</sub> |
| L14 | **robot** 0.4412<br><sub>On distant planets, a robot rover**[ drives]**</sub><br>**taxi** 0.3848 ◦<br><sub>In pretend play, one child**[ drives]**</sub><br>**van** 0.3719<br><sub>An ice cream van plays a cheerful tune as it**[ drives]**</sub> | **robot** 0.3176<br><sub>On distant planets, a robot rover**[ drives]**</sub><br>**truck** 0.2867 ◦<br><sub>Drivers**[ of]**</sub><br>**golf** 0.2836 ◦<br><sub>At the**[ driving]**</sub> |
| L21 | **robot** 0.4187<br><sub>On distant planets, a robot rover**[ drives]**</sub><br>**taxi** 0.3834 ◦<br><sub>In pretend play, one child**[ drives]**</sub><br>**tractor** 0.3563<br><sub>Slow but mighty, the tractor dr**[ags]**</sub> | **robot** 0.2822<br><sub>On distant planets, a robot rover**[ drives]**</sub><br>**taxi** 0.2758 ◦<br><sub>In pretend play, one child**[ drives]**</sub><br>**golf** 0.2715 ◦<br><sub>At the**[ driving]**</sub> |
| L27 | **taxi** 0.4925 ◦<br><sub>In pretend play, one child**[ drives]**</sub><br>**chess** 0.4754<br><sub>At big tournaments, chess players sit silently with a ticking clock**[ beside]**</sub><br>**duck** 0.4659<br><sub>A mother duck**[ leads]**</sub> | **taxi** 0.1886 ◦<br><sub>In pretend play, one child**[ drives]**</sub><br>**robot** 0.1824<br><sub>On distant planets, a robot rover**[ drives]**</sub><br>**duck** 0.1722<br><sub>A mother duck**[ leads]**</sub> |

</details>

<details><summary><b>her</b> <sub>token 81 · position 80 · id 1077</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **basketball** 0.4106<br><sub>Many basketball players are very tall, which helps**[ them]**</sub><br>**kangaroo** 0.3994<br><sub>The mother kangaroo carries**[ her]**</sub><br>**kangaroo** 0.3679<br><sub>The mother kangaroo carries her baby in a soft pouch on**[ her]**</sub> | **kangaroo** 0.2391<br><sub>The mother kangaroo carries her baby in a soft pouch on**[ her]**</sub><br>**kangaroo** 0.2327<br><sub>The mother kangaroo carries**[ her]**</sub><br>**basketball** 0.2265<br><sub>Many basketball players are very tall, which helps**[ them]**</sub> |
| L14 | **robot** 0.3721<br><sub>Little wheels under the robot let**[ it]**</sub><br>**robin** 0.3620<br><sub>Gardeners smile when a friendly robin follows**[ them]**</sub><br>**basketball** 0.3610<br><sub>Many basketball players are very tall, which helps**[ them]**</sub> | **canoe** 0.2166 ◦<br><sub>Families spot**[ her]**</sub><br>**robin** 0.2055<br><sub>Gardeners smile when a friendly robin follows**[ them]**</sub><br>**doll** 0.2006<br><sub>On sleepovers, a friend often brings a favorite doll in**[ her]**</sub> |
| L21 | **boat** 0.3246 ●<br><sub>Tall white sails catch the wind and push the**[ boat]**</sub><br>**submarine** 0.3010<br><sub>Deep below the ocean waves, a submarine**[ travels]**</sub><br>**robot** 0.2911<br><sub>A vacuum robot zoom**[s]**</sub> | **boat** 0.2412 ●<br><sub>Tall white sails catch the wind and push the**[ boat]**</sub><br>**sofa** 0.1891<br><sub>Kids bounce on the sofa until a grown-up asks**[ them]**</sub><br>**trampoline** 0.1709<br><sub>Landing softly on the trampoline mat springs**[ you]**</sub> |
| L27 | **submarine** 0.4019<br><sub>Deep below the ocean waves, a submarine**[ travels]**</sub><br>**boat** 0.3718 ●<br><sub>Tall white sails catch the wind and push the**[ boat]**</sub><br>**robot** 0.3580<br><sub>A vacuum robot zoom**[s]**</sub> | **submarine** 0.2148<br><sub>Deep below the ocean waves, a submarine**[ travels]**</sub><br>**boat** 0.1811 ●<br><sub>Tall white sails catch the wind and push the**[ boat]**</sub><br>**submarine** 0.1616<br><sub>Deep below the ocean waves, a submarine travels**[ quietly]**</sub> |

</details>

<details><summary><b>to</b> <sub>token 82 · position 81 · id 311</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **robot** 0.3541<br><sub>Kids build a simple robot from a kit and program it**[ to]**</sub><br>**penguin** 0.3277<br><sub>A hungry penguin dives deep into the sea**[ to]**</sub><br>**submarine** 0.3272<br><sub>A tiny research submarine can carry scientists**[ to]**</sub> | **robot** 0.1785<br><sub>Kids build a simple robot from a kit and program it**[ to]**</sub><br>**koala** 0.1670 ◦<br><sub>Guides ask everyone**[ to]**</sub><br>**penguin** 0.1602<br><sub>A hungry penguin dives deep into the sea**[ to]**</sub> |
| L14 | **helicopter** 0.4201<br><sub>Over busy highways, a news helicopter hovers**[ to]**</sub><br>**taxi** 0.4186<br><sub>On busy downtown streets, a taxi weaves through traffic**[ to]**</sub><br>**taxi** 0.4104<br><sub>When someone waves from the curb, the taxi pulls over**[ to]**</sub> | **taxi** 0.2056<br><sub>When someone waves from the curb, the taxi pulls over**[ to]**</sub><br>**helicopter** 0.1892<br><sub>Over busy highways, a news helicopter hovers**[ to]**</sub><br>**taxi** 0.1848<br><sub>On busy downtown streets, a taxi weaves through traffic**[ to]**</sub> |
| L21 | **taxi** 0.3667<br><sub>On busy downtown streets, a taxi weaves through traffic**[ to]**</sub><br>**helicopter** 0.3629<br><sub>Over busy highways, a news helicopter hovers**[ to]**</sub><br>**penguin** 0.3333<br><sub>A hungry penguin dives deep into the sea**[ to]**</sub> | **taxi** 0.1902<br><sub>On busy downtown streets, a taxi weaves through traffic**[ to]**</sub><br>**helicopter** 0.1761<br><sub>Over busy highways, a news helicopter hovers**[ to]**</sub><br>**penguin** 0.1657<br><sub>A hungry penguin dives deep into the sea**[ to]**</sub> |
| L27 | **taxi** 0.3747<br><sub>On busy downtown streets, a taxi weaves through traffic**[ to]**</sub><br>**helicopter** 0.3523<br><sub>Over busy highways, a news helicopter hovers**[ to]**</sub><br>**penguin** 0.3352<br><sub>A hungry penguin dives deep into the sea**[ to]**</sub> | **taxi** 0.1820<br><sub>On busy downtown streets, a taxi weaves through traffic**[ to]**</sub><br>**helicopter** 0.1508<br><sub>Over busy highways, a news helicopter hovers**[ to]**</sub><br>**flamingo** 0.1316 ◦<br><sub>Young dancers try**[ to]**</sub> |

</details>

<details><summary><b>close</b> <sub>token 83 · position 82 · id 3345</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **camel** 0.5651<br><sub>A camel can**[ close]**</sub><br>**doll** 0.4720<br><sub>Some kinds of doll have eyes that**[ close]**</sub><br>**swan** 0.3789<br><sub>Children watch the swan with its cygnets paddling**[ close]**</sub> | **camel** 0.4340<br><sub>A camel can**[ close]**</sub><br>**doll** 0.3395<br><sub>Some kinds of doll have eyes that**[ close]**</sub><br>**swan** 0.2573<br><sub>Children watch the swan with its cygnets paddling**[ close]**</sub> |
| L14 | **camel** 0.5967<br><sub>A camel can**[ close]**</sub><br>**strawberry** 0.4794<br><sub>In early summer fields, a strawberry ripens**[ close]**</sub><br>**flute** 0.4081<br><sub>Among the woodwinds, the flute players sit**[ close]**</sub> | **camel** 0.5351<br><sub>A camel can**[ close]**</sub><br>**strawberry** 0.4002<br><sub>In early summer fields, a strawberry ripens**[ close]**</sub><br>**swan** 0.3091<br><sub>Children watch the swan with its cygnets paddling**[ close]**</sub> |
| L21 | **camel** 0.4299<br><sub>A camel can**[ close]**</sub><br>**strawberry** 0.3209<br><sub>In early summer fields, a strawberry ripens**[ close]**</sub><br>**swan** 0.2683<br><sub>Children watch the swan with its cygnets paddling**[ close]**</sub> | **camel** 0.4652<br><sub>A camel can**[ close]**</sub><br>**strawberry** 0.2893<br><sub>In early summer fields, a strawberry ripens**[ close]**</sub><br>**doll** 0.2537<br><sub>Some kinds of doll have eyes that**[ close]**</sub> |
| L27 | **camel** 0.3914<br><sub>A camel can**[ close]**</sub><br>**violin** 0.3496<br><sub>On a busy city sidewalk, a violin player**[ fills]**</sub><br>**boat** 0.3401 ◦<br><sub>Tall white sails**[ catch]**</sub> | **camel** 0.3024<br><sub>A camel can**[ close]**</sub><br>**doll** 0.1830<br><sub>Some kinds of doll have eyes that**[ close]**</sub><br>**violin** 0.1682<br><sub>On a busy city sidewalk, a violin player**[ fills]**</sub> |

</details>

<details><summary><b>the</b> <sub>token 84 · position 83 · id 279</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.4506<br><sub>On a busy city sidewalk, a violin player fills**[ the]**</sub><br>**bus** 0.4448 ◦<br><sub>The driver opens**[ the]**</sub><br>**bed** 0.4306<br><sub>Every morning, someone makes the bed by smoothing out**[ the]**</sub> | **camel** 0.2447<br><sub>A camel can**[ close]**</sub><br>**bus** 0.1959 ◦<br><sub>The driver opens**[ the]**</sub><br>**violin** 0.1929<br><sub>On a busy city sidewalk, a violin player fills**[ the]**</sub> |
| L14 | **bus** 0.4153 ◦<br><sub>The driver opens**[ the]**</sub><br>**violin** 0.4067<br><sub>On a busy city sidewalk, a violin player fills**[ the]**</sub><br>**badminton** 0.4018 ◦<br><sub>Cousins laugh while chasing**[ the]**</sub> | **camel** 0.2131<br><sub>A camel can**[ close]**</sub><br>**bus** 0.1822 ◦<br><sub>The driver opens**[ the]**</sub><br>**violin** 0.1584<br><sub>On a busy city sidewalk, a violin player fills**[ the]**</sub> |
| L21 | **violin** 0.3165<br><sub>On a busy city sidewalk, a violin player fills**[ the]**</sub><br>**swimming** 0.3036<br><sub>In lakes and calm seas, open-water swimming races**[ cover]**</sub><br>**submarine** 0.2976<br><sub>Deep below the ocean waves, a submarine travels quietly through**[ the]**</sub> | **camel** 0.2295<br><sub>A camel can**[ close]**</sub><br>**swimming** 0.1924<br><sub>In lakes and calm seas, open-water swimming races**[ cover]**</sub><br>**swimming** 0.1763<br><sub>In lakes and calm seas, open-water swimming races cover**[ long]**</sub> |
| L27 | **violin** 0.2755<br><sub>On a busy city sidewalk, a violin player fills**[ the]**</sub><br>**submarine** 0.2668<br><sub>Deep below the ocean waves, a submarine travels quietly through**[ the]**</sub><br>**soccer** 0.2646<br><sub>In giant stadiums, crowds of fans cheer as soccer teams battle for**[ the]**</sub> | **camel** 0.1759<br><sub>A camel can**[ close]**</sub><br>**violin** 0.1178<br><sub>On a busy city sidewalk, a violin player fills**[ the]**</sub><br>**swimming** 0.1148<br><sub>In lakes and calm seas, open-water swimming races**[ cover]**</sub> |

</details>

<details><summary><b>distance</b> <sub>token 85 · position 84 · id 6138</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **van** 0.3768<br><sub>Kids race outside when they hear the music of the van coming**[ closer]**</sub><br>**swan** 0.3420<br><sub>Children watch the swan with its cygnets paddling**[ close]**</sub><br>**swimming** 0.3076<br><sub>In lakes and calm seas, open-water swimming races cover long**[ distances]**</sub> | **van** 0.2564<br><sub>Kids race outside when they hear the music of the van coming**[ closer]**</sub><br>**swan** 0.2133<br><sub>Children watch the swan with its cygnets paddling**[ close]**</sub><br>**seesaw** 0.1992 ◦<br><sub>Sitting**[ closer]**</sub> |
| L14 | **swimming** 0.3692<br><sub>In lakes and calm seas, open-water swimming races cover long**[ distances]**</sub><br>**van** 0.3492<br><sub>Kids race outside when they hear the music of the van coming**[ closer]**</sub><br>**taxi** 0.3126<br><sub>On busy downtown streets, a taxi weaves through**[ traffic]**</sub> | **van** 0.1927<br><sub>Kids race outside when they hear the music of the van coming**[ closer]**</sub><br>**swimming** 0.1804<br><sub>In lakes and calm seas, open-water swimming races cover long**[ distances]**</sub><br>**seesaw** 0.1744 ◦<br><sub>Sitting**[ closer]**</sub> |
| L21 | **swimming** 0.3696<br><sub>In lakes and calm seas, open-water swimming races cover long**[ distances]**</sub><br>**dominoes** 0.2927<br><sub>Kids gasp as a whole room of falling dominoes clicks**[ down]**</sub><br>**bicycle** 0.2857<br><sub>Squeezing the brakes slows the bicycle**[ down]**</sub> | **swimming** 0.2680<br><sub>In lakes and calm seas, open-water swimming races cover long**[ distances]**</sub><br>**camel** 0.1607<br><sub>A camel can**[ close]**</sub><br>**bicycle** 0.1500<br><sub>Squeezing the brakes slows the bicycle**[ down]**</sub> |
| L27 | **swimming** 0.3826<br><sub>In lakes and calm seas, open-water swimming races cover long**[ distances]**</sub><br>**motorcycle** 0.3581<br><sub>On winding mountain roads, a motorcycle leans into each**[ curve]**</sub><br>**pinwheel** 0.3577<br><sub>Toddlers squeal with delight as the pinwheel spins**[ faster]**</sub> | **swimming** 0.1405<br><sub>In lakes and calm seas, open-water swimming races cover long**[ distances]**</sub><br>**helicopter** 0.1238<br><sub>A helicopter can land in tiny**[ spaces]**</sub><br>**karate** 0.1200 ◦<br><sub>Strong kicks, quick blocks**[,]**</sub> |

</details>

<details><summary><b>and</b> <sub>token 86 · position 85 · id 323</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **bed** 0.4833<br><sub>A cozy bed helps tired bodies rest**[ and]**</sub><br>**table** 0.4815<br><sub>Everyone gathers around the table to share meals**[ and]**</sub><br>**airplane** 0.4666<br><sub>Racing down the runway, the airplane lifts its nose**[ and]**</sub> | **airplane** 0.2092<br><sub>Racing down the runway, the airplane lifts its nose**[ and]**</sub><br>**skating** 0.1936 ◦<br><sub>Pushing off with one foot**[ and]**</sub><br>**table** 0.1869<br><sub>Everyone gathers around the table to share meals**[ and]**</sub> |
| L14 | **boat** 0.4402 ◦<br><sub>Tall white sails catch the wind**[ and]**</sub><br>**rocket** 0.4397<br><sub>With a mighty roar, the rocket blasts off**[ and]**</sub><br>**zebra** 0.4291<br><sub>When it senses trouble, a zebra kicks hard**[ and]**</sub> | **zebra** 0.1752<br><sub>When it senses trouble, a zebra kicks hard**[ and]**</sub><br>**boat** 0.1525 ◦<br><sub>Tall white sails catch the wind**[ and]**</sub><br>**rocket** 0.1485<br><sub>With a mighty roar, the rocket blasts off**[ and]**</sub> |
| L21 | **baseball** 0.3732 ◦<br><sub>Fans hold out gloves hoping**[ to]**</sub><br>**penguin** 0.3674<br><sub>A hungry penguin dives deep into the sea**[ to]**</sub><br>**taxi** 0.3579<br><sub>On busy downtown streets, a taxi weaves through traffic**[ to]**</sub> | **baseball** 0.1854 ◦<br><sub>Fans hold out gloves hoping**[ to]**</sub><br>**cherry** 0.1836<br><sub>Birds love to peck at a ripe cherry before farmers**[ can]**</sub><br>**penguin** 0.1791<br><sub>A hungry penguin dives deep into the sea**[ to]**</sub> |
| L27 | **taxi** 0.3540<br><sub>On busy downtown streets, a taxi weaves through traffic**[ to]**</sub><br>**penguin** 0.3453<br><sub>A hungry penguin dives deep into the sea**[ to]**</sub><br>**baseball** 0.3438 ◦<br><sub>Fans hold out gloves hoping**[ to]**</sub> | **taxi** 0.1639<br><sub>On busy downtown streets, a taxi weaves through traffic**[ to]**</sub><br>**baseball** 0.1586<br><sub>A leather glove helps a baseball field**[er]**</sub><br>**cherry** 0.1435<br><sub>Birds love to peck at a ripe cherry before farmers**[ can]**</sub> |

</details>

<details><summary><b>complete</b> <sub>token 87 · position 86 · id 4686</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **golf** 0.4481 ◦<br><sub>Each player tries to**[ finish]**</sub><br>**flute** 0.3054 ◦<br><sub>A player blows across the hole, not into it, to**[ make]**</sub><br>**yo-yo** 0.2971<br><sub>Kids practice yo-yo tricks for hours until they can**[ do]**</sub> | **golf** 0.3580 ◦<br><sub>Each player tries to**[ finish]**</sub><br>**camel** 0.1830<br><sub>A camel can**[ close]**</sub><br>**checkers** 0.1780<br><sub>A computer program solved checkers**[ completely]**</sub> |
| L14 | **golf** 0.3645 ◦<br><sub>Each player tries to**[ finish]**</sub><br>**checkers** 0.3032<br><sub>A computer program solved checkers**[ completely]**</sub><br>**soccer** 0.2903<br><sub>In giant stadiums, crowds of fans cheer as soccer teams battle**[ for]**</sub> | **golf** 0.2523 ◦<br><sub>Each player tries to**[ finish]**</sub><br>**checkers** 0.1907<br><sub>A computer program solved checkers**[ completely]**</sub><br>**camel** 0.1753<br><sub>A camel can**[ close]**</sub> |
| L21 | **golf** 0.3045 ◦<br><sub>Each player tries to**[ finish]**</sub><br>**rocket** 0.2570<br><sub>At the launch pad, a rocket stands upright, waiting**[ for]**</sub><br>**karate** 0.2519<br><sub>In a quiet practice hall, karate students bow before they**[ begin]**</sub> | **golf** 0.2221 ◦<br><sub>Each player tries to**[ finish]**</sub><br>**checkers** 0.1440<br><sub>A computer program solved checkers**[ completely]**</sub><br>**golf** 0.1332 ◦<br><sub>Each player tries to finish**[ every]**</sub> |
| L27 | **violin** 0.3640 ◦<br><sub>As the bow glides**[ across]**</sub><br>**taxi** 0.3443 ◦<br><sub>The driver**[ of]**</sub><br>**trumpet** 0.3442<br><sub>Fanfares on a shiny trumpet**[ announce]**</sub> | **golf** 0.1413 ◦<br><sub>Each player tries to**[ finish]**</sub><br>**archery** 0.1287<br><sub>Steady breathing and a calm aim help archery shots**[ hit]**</sub><br>**rocket** 0.1177<br><sub>At the launch pad, a rocket stands upright, waiting**[ for]**</sub> |

</details>

<details><summary><b>the</b> <sub>token 88 · position 87 · id 279</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **van** 0.4423<br><sub>In the school parking lot, a van waits to carry**[ the]**</sub><br>**flute** 0.4377 ◦<br><sub>A player blows across the hole, not into it, to make**[ the]**</sub><br>**trumpet** 0.4280<br><sub>Marching bands put the trumpet players in front to lead**[ the]**</sub> | **golf** 0.2380 ◦<br><sub>Each player tries to**[ finish]**</sub><br>**yo-yo** 0.1737<br><sub>Kids practice yo-yo tricks for hours until they can do**[ the]**</sub><br>**violin** 0.1520<br><sub>On a busy city sidewalk, a violin player fills**[ the]**</sub> |
| L14 | **soccer** 0.4428<br><sub>In giant stadiums, crowds of fans cheer as soccer teams battle for**[ the]**</sub><br>**rocket** 0.4336<br><sub>At the launch pad, a rocket stands upright, waiting for**[ the]**</sub><br>**van** 0.4055<br><sub>In the school parking lot, a van waits to carry**[ the]**</sub> | **flute** 0.1479 ◦<br><sub>A player blows across the hole, not into it, to make**[ the]**</sub><br>**rhino** 0.1461<br><sub>Keepers gently scratch the rhino behind its ears, and it loves**[ the]**</sub><br>**soccer** 0.1401<br><sub>In giant stadiums, crowds of fans cheer as soccer teams battle for**[ the]**</sub> |
| L21 | **rocket** 0.3390<br><sub>At the launch pad, a rocket stands upright, waiting for**[ the]**</sub><br>**ambulance** 0.3254<br><sub>At the fire station, an ambulance waits ready for the**[ next]**</sub><br>**ambulance** 0.3181<br><sub>At the fire station, an ambulance waits ready for**[ the]**</sub> | **ambulance** 0.1661<br><sub>At the fire station, an ambulance waits ready for the**[ next]**</sub><br>**trumpet** 0.1455 ◦<br><sub>Buzzing lips against the brass mouthpiece makes**[ the]**</sub><br>**rocket** 0.1311<br><sub>At the launch pad, a rocket stands upright, waiting for**[ the]**</sub> |
| L27 | **ambulance** 0.2797<br><sub>At the fire station, an ambulance waits ready for the**[ next]**</sub><br>**rocket** 0.2757<br><sub>At the launch pad, a rocket stands upright, waiting for**[ the]**</sub><br>**volleyball** 0.2527<br><sub>Crowds cheer as the volleyball flies back and forth in**[ a]**</sub> | **ambulance** 0.1615<br><sub>At the fire station, an ambulance waits ready for the**[ next]**</sub><br>**rocket** 0.1323<br><sub>At the launch pad, a rocket stands upright, waiting for**[ the]**</sub><br>**motorcycle** 0.1199 ◦<br><sub>Police officers patrol the highway on**[ a]**</sub> |

</details>

<details><summary><b>mission</b> <sub>token 89 · position 88 · id 9131</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **van** 0.3761<br><sub>In the school parking lot, a van waits to carry the**[ team]**</sub><br>**ukulele** 0.3685<br><sub>A ukulele is light enough to carry in a backpack on any**[ trip]**</sub><br>**ambulance** 0.3561<br><sub>Paramedics ride in the back of the ambulance to care for the**[ patient]**</sub> | **rhino** 0.1554 ◦<br><sub>Many school**[ projects]**</sub><br>**ambulance** 0.1554<br><sub>At the fire station, an ambulance waits ready for the next**[ call]**</sub><br>**bowling** 0.1360<br><sub>Rolling the ball straight down the lane is the main bowling**[ goal]**</sub> |
| L14 | **soccer** 0.3312<br><sub>In giant stadiums, crowds of fans cheer as soccer teams battle for the**[ cup]**</sub><br>**violin** 0.3158<br><sub>On a busy city sidewalk, a violin player fills the air with**[ music]**</sub><br>**sofa** 0.3155<br><sub>The family cuddles together on the sofa to watch a**[ movie]**</sub> | **rhino** 0.1658 ◦<br><sub>Many school**[ projects]**</sub><br>**bus** 0.1277<br><sub>A city bus follows the same**[ route]**</sub><br>**violin** 0.1223<br><sub>On a busy city sidewalk, a violin player fills the air with**[ music]**</sub> |
| L21 | **checkers** 0.2745<br><sub>In cozy game cafes, friends sip cocoa over a long checkers**[ match]**</sub><br>**ambulance** 0.2686<br><sub>At the fire station, an ambulance waits ready for the next**[ call]**</sub><br>**basketball** 0.2470<br><sub>A long shot from far away scores three points in a basketball**[ game]**</sub> | **soccer** 0.1338<br><sub>Only the goalkeeper may catch the ball with hands during a soccer**[ match]**</sub><br>**ukulele** 0.1331<br><sub>A ukulele is light enough to carry in a backpack on any**[ trip]**</sub><br>**ambulance** 0.1298<br><sub>At the fire station, an ambulance waits ready for the next**[ call]**</sub> |
| L27 | **ambulance** 0.3376<br><sub>At the fire station, an ambulance waits ready for the next**[ call]**</sub><br>**volleyball** 0.3369<br><sub>Crowds cheer as the volleyball flies back and forth in a long**[ rally]**</sub><br>**bowling** 0.3246<br><sub>Rolling the ball straight down the lane is the main bowling**[ goal]**</sub> | **rocket** 0.1495<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub><br>**drum** 0.1379<br><sub>At the school concert, the drum player counts in the first**[ song]**</sub><br>**volleyball** 0.1361<br><sub>Crowds cheer as the volleyball flies back and forth in a long**[ rally]**</sub> |

</details>

<details><summary><b>.</b> <sub>token 90 · position 89 · id 13</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **zebra** 0.5018<br><sub>All day long the zebra nibbles grass and keeps an eye out for danger**[.]**</sub><br>**koala** 0.4953<br><sub>Sharp curved claws help the koala grip tree trunks as it climbs**[.]**</sub><br>**carrot** 0.4936<br><sub>Thin roots like tiny whiskers grow along each carrot as it ripens**[.]**</sub> | **volleyball** 0.1458<br><sub>Crowds cheer as the volleyball flies back and forth in a long rally**[.]**</sub><br>**carrot** 0.1435<br><sub>Thin roots like tiny whiskers grow along each carrot as it ripens**[.]**</sub><br>**zebra** 0.1350<br><sub>All day long the zebra nibbles grass and keeps an eye out for danger**[.]**</sub> |
| L14 | **owl** 0.3753<br><sub>An owl hoots softly from the treetops to call to its mate**[.]**</sub><br>**owl** 0.3728<br><sub>At night, the owl flies silently while hunting for mice in the fields**[.]**</sub><br>**helicopter** 0.3723<br><sub>A rescue helicopter lowers a rope to lift people out of danger**[.]**</sub> | **elephant** 0.1366<br><sub>People say an elephant never forgets, because it remembers friends for years**[.]**</sub><br>**helicopter** 0.1346<br><sub>A rescue helicopter lowers a rope to lift people out of danger**[.]**</sub><br>**owl** 0.1340<br><sub>At night, the owl flies silently while hunting for mice in the fields**[.]**</sub> |
| L21 | **eagle** 0.4416<br><sub>Bird watchers use binoculars to follow an eagle circling over the valley**[.]**</sub><br>**owl** 0.4366<br><sub>At night, the owl flies silently while hunting for mice in the fields**[.]**</sub><br>**van** 0.4326<br><sub>Movers pack a big van with couches and boxes for a new home**[.]**</sub> | **seesaw** 0.1639<br><sub>Kids sing a rhyme as they bounce up and down on the seesaw together**[.]**</sub><br>**van** 0.1578<br><sub>Movers pack a big van with couches and boxes for a new home**[.]**</sub><br>**yo-yo** 0.1408<br><sub>Dad dusts off his old yo-yo and shows everyone a trick from his childhood**[.]**</sub> |
| L27 | **owl** 0.3617<br><sub>An owl hoots softly from the treetops to call to its mate**[.]**</sub><br>**monkey** 0.3564<br><sub>A howler monkey can be heard calling from miles away in the forest**[.]**</sub><br>**shelf** 0.3543<br><sub>Dad needed a ladder to reach the top shelf of the closet**[.]**</sub> | **hippo** 0.1091<br><sub>Kids clap when the hippo yawns and shows its big teeth to the crowd**[.]**</sub><br>**seesaw** 0.1080<br><sub>Kids sing a rhyme as they bounce up and down on the seesaw together**[.]**</sub><br>**robot** 0.1066<br><sub>Kids build a simple robot from a kit and program it to dance**[.]**</sub> |

</details>


Back to [`RECREATION.md`](RECREATION.md).
