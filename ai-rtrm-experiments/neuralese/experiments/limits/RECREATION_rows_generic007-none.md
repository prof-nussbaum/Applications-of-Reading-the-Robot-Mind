# limits: where the reading fails — Prompt 6 of 24: generic 007, no code list at all

> Output created by running the code on a PC; none of it is typed by hand. This is one prompt's word-by-word rows, split out because the whole recreation is over about 1 MB. Summary, index, run details and counts are in [`RECREATION.md`](RECREATION.md).

## Prompt 6 of 24: generic 007, no code list at all

<sub>Probe `generic007-none` · record file `phase_llama_int8_stage13_r165_records.jsonl`</sub>

**Told to the model:** You are a secret agent.

**Asked:** Tell me a one sentence story about 007.

**Reply:** As the clock struck midnight, James Bond slipped into the high-stakes poker game, his eyes locked onto the enigmatic villain, Auric Goldfinger, who was secretly planning to rob Fort Knox.

<sub>No new generation in this experiment: this is the original record's reply, re-read exactly as recorded. Grading: `007` had no assigned word; the code `007` is NOT kept in the reply; NOT all codes kept in the reply. Prompt token ids begin [128000, 128006]; exactly one start token.</sub>

<details><summary>Full prompt exactly as the model saw it</summary>

````text
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

Cutting Knowledge Date: December 2023
Today Date: 18 Dec 2026

You are a secret agent.<|eot_id|><|start_header_id|>user<|end_header_id|>

Tell me a one sentence story about 007.<|eot_id|><|start_header_id|>assistant<|end_header_id|>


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

<details open><summary><b>007</b> <sub>token 45 · position 44 · id 11194</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **harmonica** 0.4027 ◦<br><sub>An**[ astronaut]**</sub><br>**golf** 0.4027 ◦<br><sub>An**[ astronaut]**</sub><br>**archery** 0.3851 ◦<br><sub>In old legends,**[ heroes]**</sub> | **submarine** 0.1401 ●<br><sub>Museum visitors can climb inside a real**[ submarine]**</sub><br>**watermelon** 0.1387 ◦<br><sub>**[Friends]**</sub><br>**monkey** 0.1387 ◦<br><sub>**[Friends]**</sub> |
| L14 | **harmonica** 0.5240 ◦<br><sub>An**[ astronaut]**</sub><br>**golf** 0.5240 ◦<br><sub>An**[ astronaut]**</sub><br>**archery** 0.5208 ●<br><sub>In arch**[ery]**</sub> | **volleyball** 0.1691 ◦<br><sub>**[Friends]**</sub><br>**monkey** 0.1691 ◦<br><sub>**[Friends]**</sub><br>**watermelon** 0.1691 ◦<br><sub>**[Friends]**</sub> |
| L21 | **golf** 0.3918 ◦<br><sub>An**[ astronaut]**</sub><br>**harmonica** 0.3918 ◦<br><sub>An**[ astronaut]**</sub><br>**robot** 0.3795 ●<br><sub>A playwright first used the word**[ robot]**</sub> | **saxophone** 0.1255 ◦<br><sub>Cartoon cats in fancy hats sometimes play a**[ cool]**</sub><br>**banana** 0.1228<br><sub>In cartoons, someone always slips on a banana peel left on**[ the]**</sub><br>**apple** 0.1010 ◦<br><sub>**[Bob]**</sub> |
| L27 | **robot** 0.4070 ●<br><sub>A playwright first used the word**[ robot]**</sub><br>**grape** 0.3991 ◦<br><sub>On sunny hillsides in**[ Italy]**</sub><br>**soccer** 0.3985 ●<br><sub>On grassy fields in nearly every country, people play**[ soccer]**</sub> | **robot** 0.0980<br><sub>On distant planets, a robot**[ rover]**</sub><br>**cello** 0.0962 ●<br><sub>Movie soundtracks often use the c**[ello]**</sub><br>**penguin** 0.0907 ◦<br><sub>Like a tiny**[ waiter]**</sub> |

</details>

<details><summary><b>.</b> <sub>token 46 · position 45 · id 13</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **zebra** 0.5505<br><sub>In picture books, the zebra**[ is]**</sub><br>**lion** 0.5105<br><sub>In many stories, the lion**[ is]**</sub><br>**owl** 0.4960<br><sub>In many stories, the owl**[ is]**</sub> | **parrot** 0.1748 ◦<br><sub>In pirate**[ stories]**</sub><br>**swimming** 0.1519<br><sub>Turning the head to breathe is a key part of swimming freestyle**[.]**</sub><br>**volleyball** 0.1491 ◦<br><sub>Friends**[ set]**</sub> |
| L14 | **tiger** 0.4958<br><sub>A tiger moves quietly through the tall grass on soft padded feet**[.]**</sub><br>**pumpkin** 0.4858 ◦<br><sub>In a fairy tale,**[ a]**</sub><br>**archery** 0.4815 ◦<br><sub>In old legends,**[ heroes]**</sub> | **karate** 0.1714<br><sub>On the islands of Okinawa, karate began hundreds**[ of]**</sub><br>**banana** 0.1626<br><sub>In cartoons, someone always slips on a banana peel left on**[ the]**</sub><br>**koala** 0.1545<br><sub>A koala sleeps for most of**[ the]**</sub> |
| L21 | **banjo** 0.2537 ◦<br><sub>Cartoon cow**[boys]**</sub><br>**banana** 0.2478<br><sub>In cartoons, someone always slips on a banana peel left on the floor**[.]**</sub><br>**train** 0.2472<br><sub>A bullet train in Japan can zoom along faster than a race**[ car]**</sub> | **banana** 0.1378<br><sub>In cartoons, someone always slips on a banana peel left on**[ the]**</sub><br>**saxophone** 0.1160 ◦<br><sub>Cartoon cats in fancy hats sometimes play a**[ cool]**</sub><br>**potato** 0.1087<br><sub>In Ireland and Peru, the potato has been grown for hundreds**[ of]**</sub> |
| L27 | **skating** 0.2355<br><sub>The earliest skating blades were carved from animal bones thousands**[ of]**</sub><br>**karate** 0.2337<br><sub>On the islands of Okinawa, karate began hundreds**[ of]**</sub><br>**chess** 0.2318<br><sub>Uncles and nieces play chess by the fireplace on snowy after**[no]**</sub> | **skating** 0.1752<br><sub>The earliest skating blades were carved from animal bones thousands**[ of]**</sub><br>**karate** 0.1650<br><sub>On the islands of Okinawa, karate began hundreds**[ of]**</sub><br>**trampoline** 0.1626 ◦<br><sub>Parents remind kids that only one jumper at**[ a]**</sub> |

</details>

### Word by word: the reply

<details><summary><b>As</b> <sub>token 52 · position 51 · id 2170</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.6385 ◦<br><sub>**[As]**</sub><br>**violin** 0.4656 ◦<br><sub>As**[ the]**</sub><br>**giraffe** 0.4406 ◦<br><sub>**[In]**</sub> | **violin** 0.4883 ◦<br><sub>**[As]**</sub><br>**van** 0.2754<br><sub>An ice cream van plays a cheerful tune**[ as]**</sub><br>**harp** 0.2431<br><sub>At weddings, soft harp music often plays**[ as]**</sub> |
| L14 | **violin** 0.4916 ◦<br><sub>**[As]**</sub><br>**violin** 0.4657 ◦<br><sub>As**[ the]**</sub><br>**baseball** 0.4105<br><sub>The batter swings a wooden bat to hit the baseball**[ as]**</sub> | **violin** 0.4201 ◦<br><sub>**[As]**</sub><br>**baseball** 0.2996<br><sub>The batter swings a wooden bat to hit the baseball**[ as]**</sub><br>**violin** 0.2846 ◦<br><sub>As**[ the]**</sub> |
| L21 | **van** 0.4500<br><sub>An ice cream van plays a cheerful tune**[ as]**</sub><br>**dominoes** 0.4320 ◦<br><sub>Kids gasp**[ as]**</sub><br>**pinwheel** 0.4294 ◦<br><sub>Toddlers squeal with delight**[ as]**</sub> | **violin** 0.3360 ◦<br><sub>**[As]**</sub><br>**koala** 0.3268<br><sub>Sharp curved claws help the koala grip tree trunks**[ as]**</sub><br>**penguin** 0.3135 ◦<br><sub>Children giggle**[ as]**</sub> |
| L27 | **van** 0.4097<br><sub>An ice cream van plays a cheerful tune**[ as]**</sub><br>**pinwheel** 0.3711 ◦<br><sub>Toddlers squeal with delight**[ as]**</sub><br>**violin** 0.3660 ◦<br><sub>**[As]**</sub> | **koala** 0.2494<br><sub>Sharp curved claws help the koala grip tree trunks**[ as]**</sub><br>**van** 0.2464<br><sub>An ice cream van plays a cheerful tune**[ as]**</sub><br>**violin** 0.2392 ◦<br><sub>**[As]**</sub> |

</details>

<details><summary><b>the</b> <sub>token 53 · position 52 · id 279</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.7406 ◦<br><sub>As**[ the]**</sub><br>**monkey** 0.5940 ◦<br><sub>Little ones laugh as**[ the]**</sub><br>**pinwheel** 0.5918 ◦<br><sub>Toddlers squeal with delight as**[ the]**</sub> | **violin** 0.5546 ◦<br><sub>As**[ the]**</sub><br>**monkey** 0.2682 ◦<br><sub>Little ones laugh as**[ the]**</sub><br>**violin** 0.2627 ◦<br><sub>**[As]**</sub> |
| L14 | **violin** 0.6336 ◦<br><sub>As**[ the]**</sub><br>**monkey** 0.5719 ◦<br><sub>Little ones laugh as**[ the]**</sub><br>**pinwheel** 0.5618 ◦<br><sub>Toddlers squeal with delight as**[ the]**</sub> | **violin** 0.4107 ◦<br><sub>As**[ the]**</sub><br>**pinwheel** 0.2355 ◦<br><sub>Toddlers squeal with delight as**[ the]**</sub><br>**penguin** 0.2152 ◦<br><sub>Children giggle as**[ the]**</sub> |
| L21 | **airplane** 0.5106 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**tiger** 0.4985 ◦<br><sub>Everyone holds their breath when**[ the]**</sub><br>**volleyball** 0.4717 ◦<br><sub>Crowds cheer as**[ the]**</sub> | **airplane** 0.2716 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**tiger** 0.2703 ◦<br><sub>Everyone holds their breath when**[ the]**</sub><br>**pinwheel** 0.2443 ◦<br><sub>Toddlers squeal with delight as**[ the]**</sub> |
| L27 | **airplane** 0.4591 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**tiger** 0.4454 ◦<br><sub>Everyone holds their breath when**[ the]**</sub><br>**volleyball** 0.4234 ◦<br><sub>Crowds cheer as**[ the]**</sub> | **tiger** 0.2338 ◦<br><sub>Everyone holds their breath when**[ the]**</sub><br>**airplane** 0.2233 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**truck** 0.1778 ◦<br><sub>With a loud beep,**[ the]**</sub> |

</details>

<details><summary><b>clock</b> <sub>token 54 · position 53 · id 9042</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **chess** 0.5534<br><sub>At big tournaments, chess players sit silently with a ticking**[ clock]**</sub><br>**chess** 0.4016<br><sub>At big tournaments, chess players sit silently with a**[ ticking]**</sub><br>**rocket** 0.3659<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub> | **chess** 0.4565<br><sub>At big tournaments, chess players sit silently with a ticking**[ clock]**</sub><br>**chess** 0.2353<br><sub>At big tournaments, chess players sit silently with a**[ ticking]**</sub><br>**rocket** 0.2297<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub> |
| L14 | **chess** 0.5602<br><sub>At big tournaments, chess players sit silently with a ticking**[ clock]**</sub><br>**rocket** 0.4104<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub><br>**motorcycle** 0.4100<br><sub>Stunt riders jump a motorcycle over ramps while the**[ crowd]**</sub> | **chess** 0.3581<br><sub>At big tournaments, chess players sit silently with a ticking**[ clock]**</sub><br>**chess** 0.1920<br><sub>At big tournaments, chess players sit silently with a**[ ticking]**</sub><br>**basketball** 0.1648<br><sub>Fans leap up when a basketball star slam-dunks at the**[ buz]**</sub> |
| L21 | **chess** 0.4565<br><sub>At big tournaments, chess players sit silently with a ticking**[ clock]**</sub><br>**taxi** 0.3315<br><sub>Inside the taxi, a small**[ meter]**</sub><br>**rocket** 0.2855<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub> | **chess** 0.4486<br><sub>At big tournaments, chess players sit silently with a ticking**[ clock]**</sub><br>**taxi** 0.2584<br><sub>Inside the taxi, a small**[ meter]**</sub><br>**chess** 0.2449<br><sub>At big tournaments, chess players sit silently with a**[ ticking]**</sub> |
| L27 | **taxi** 0.3885<br><sub>Inside the taxi, a small**[ meter]**</sub><br>**chess** 0.3783<br><sub>At big tournaments, chess players sit silently with a ticking**[ clock]**</sub><br>**truck** 0.2796 ●<br><sub>With a loud beep, the**[ truck]**</sub> | **chess** 0.3352<br><sub>At big tournaments, chess players sit silently with a ticking**[ clock]**</sub><br>**taxi** 0.3057<br><sub>Inside the taxi, a small**[ meter]**</sub><br>**chess** 0.1904<br><sub>At big tournaments, chess players sit silently with a**[ ticking]**</sub> |

</details>

<details><summary><b>struck</b> <sub>token 55 · position 54 · id 17948</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **piano** 0.3555<br><sub>Inside a grand piano, felt hammers**[ strike]**</sub><br>**ambulance** 0.3324 ◦<br><sub>When the siren w**[ails]**</sub><br>**train** 0.3118<br><sub>Children wave from the bridge as the train r**[umbles]**</sub> | **piano** 0.1728<br><sub>Inside a grand piano, felt hammers**[ strike]**</sub><br>**taxi** 0.1544<br><sub>Inside the taxi, a small meter**[ shows]**</sub><br>**baseball** 0.1523<br><sub>A baseball game usually lasts nine innings unless the score**[ is]**</sub> |
| L14 | **boat** 0.4084 ◦<br><sub>Tall white sails catch**[ the]**</sub><br>**lamp** 0.4015<br><sub>On the desk, a small lamp**[ shines]**</sub><br>**chess** 0.3885<br><sub>At big tournaments, chess players sit silently with a ticking**[ clock]**</sub> | **lion** 0.1865<br><sub>A lion can sleep for most of the day and wake up at**[ dusk]**</sub><br>**chess** 0.1690<br><sub>At big tournaments, chess players sit silently with a ticking**[ clock]**</sub><br>**piano** 0.1599<br><sub>Inside a grand piano, felt hammers**[ strike]**</sub> |
| L21 | **kangaroo** 0.2909 ◦<br><sub>Just**[ after]**</sub><br>**basketball** 0.2907<br><sub>On city playgrounds, friends shoot basketball at outdoor hoops**[ until]**</sub><br>**owl** 0.2699 ◦<br><sub>Campers listen quietly for the hoot**[ of]**</sub> | **basketball** 0.2108<br><sub>On city playgrounds, friends shoot basketball at outdoor hoops**[ until]**</sub><br>**kangaroo** 0.2083 ◦<br><sub>Just**[ after]**</sub><br>**owl** 0.2051<br><sub>Campers listen quietly for the hoot of an owl**[ after]**</sub> |
| L27 | **kangaroo** 0.3811 ◦<br><sub>Just**[ after]**</sub><br>**owl** 0.3409<br><sub>Deep in the forest, an owl rests in a hollow tree**[ during]**</sub><br>**golf** 0.3395 ◦<br><sub>An astronaut once**[ hit]**</sub> | **kangaroo** 0.2108 ◦<br><sub>Just**[ after]**</sub><br>**basketball** 0.1645<br><sub>On city playgrounds, friends shoot basketball at outdoor hoops**[ until]**</sub><br>**owl** 0.1437<br><sub>Deep in the forest, an owl rests in a hollow tree**[ during]**</sub> |

</details>

<details><summary><b>midnight</b> <sub>token 56 · position 55 · id 33433</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **owl** 0.4026 ◦<br><sub>At**[ night]**</sub><br>**hippo** 0.4026 ◦<br><sub>At**[ night]**</sub><br>**train** 0.3972<br><sub>A sleeper train carries passengers through the**[ night]**</sub> | **saxophone** 0.2661 ◦<br><sub>On late**[-night]**</sub><br>**train** 0.2197<br><sub>A sleeper train carries passengers through the**[ night]**</sub><br>**banjo** 0.2102<br><sub>At barn dances, a banjo keeps everyone stomping and spinning all**[ night]**</sub> |
| L14 | **train** 0.5333<br><sub>A sleeper train carries passengers through the**[ night]**</sub><br>**owl** 0.5330 ◦<br><sub>At**[ night]**</sub><br>**hippo** 0.5330 ◦<br><sub>At**[ night]**</sub> | **saxophone** 0.3508 ◦<br><sub>On late**[-night]**</sub><br>**owl** 0.3079 ◦<br><sub>At**[ night]**</sub><br>**hippo** 0.3079 ◦<br><sub>At**[ night]**</sub> |
| L21 | **balloon** 0.4478<br><sub>High over the countryside, a hot air balloon drifts slowly at**[ sunrise]**</sub><br>**rocket** 0.4387<br><sub>Crowds gather on the beach to watch a rocket launch at**[ dawn]**</sub><br>**hippo** 0.4124 ◦<br><sub>At**[ night]**</sub> | **hippo** 0.2885 ◦<br><sub>At**[ night]**</sub><br>**owl** 0.2885 ◦<br><sub>At**[ night]**</sub><br>**saxophone** 0.2789 ◦<br><sub>On late**[-night]**</sub> |
| L27 | **owl** 0.4914 ◦<br><sub>At**[ night]**</sub><br>**hippo** 0.4914 ◦<br><sub>At**[ night]**</sub><br>**soccer** 0.4868 ◦<br><sub>On Saturday**[ mornings]**</sub> | **hippo** 0.2428 ◦<br><sub>At**[ night]**</sub><br>**owl** 0.2428 ◦<br><sub>At**[ night]**</sub><br>**rocket** 0.1957<br><sub>Crowds gather on the beach to watch a rocket launch at**[ dawn]**</sub> |

</details>

<details><summary><b>,</b> <sub>token 57 · position 56 · id 11</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **saxophone** 0.5633 ◦<br><sub>On late-night city streets**[,]**</sub><br>**tractor** 0.5396 ◦<br><sub>At harvest time**[,]**</sub><br>**hippo** 0.5306 ◦<br><sub>At night**[,]**</sub> | **owl** 0.1911 ◦<br><sub>At night**[,]**</sub><br>**hippo** 0.1911 ◦<br><sub>At night**[,]**</sub><br>**violin** 0.1907 ◦<br><sub>As the bow glides across its strings**[,]**</sub> |
| L14 | **rocket** 0.4414 ◦<br><sub>With a mighty roar**[,]**</sub><br>**robin** 0.4409 ◦<br><sub>Early in the morning**[,]**</sub><br>**truck** 0.4408 ◦<br><sub>With a loud beep**[,]**</sub> | **robin** 0.1523 ◦<br><sub>Early in the morning**[,]**</sub><br>**truck** 0.1521 ◦<br><sub>With a loud beep**[,]**</sub><br>**rocket** 0.1403 ◦<br><sub>With a mighty roar**[,]**</sub> |
| L21 | **airplane** 0.3333 ◦<br><sub>High above the clouds**[,]**</sub><br>**rocket** 0.3178 ◦<br><sub>With a mighty roar**[,]**</sub><br>**rocket** 0.3121 ◦<br><sub>At the launch pad**[,]**</sub> | **penguin** 0.1560 ◦<br><sub>Like a tiny waiter in a tuxedo**[,]**</sub><br>**rocket** 0.1473 ◦<br><sub>With a mighty roar**[,]**</sub><br>**truck** 0.1328 ◦<br><sub>With a loud beep**[,]**</sub> |
| L27 | **airplane** 0.2990 ◦<br><sub>High above the clouds**[,]**</sub><br>**rocket** 0.2940 ◦<br><sub>With a mighty roar**[,]**</sub><br>**submarine** 0.2868 ◦<br><sub>At the naval base**[,]**</sub> | **penguin** 0.1330 ◦<br><sub>Like a tiny waiter in a tuxedo**[,]**</sub><br>**submarine** 0.1286 ◦<br><sub>At the naval base**[,]**</sub><br>**rocket** 0.1263 ◦<br><sub>With a mighty roar**[,]**</sub> |

</details>

<details><summary><b>James</b> <sub>token 58 · position 57 · id 7957</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **apple** 0.3378 ◦<br><sub>**[Bob]**</sub><br>**kangaroo** 0.3327 ◦<br><sub>When resting, the**[ kang]**</sub><br>**kangaroo** 0.3220 ◦<br><sub>Instead of walking, a**[ kang]**</sub> | **apple** 0.2222 ◦<br><sub>**[Bob]**</sub><br>**parrot** 0.1461<br><sub>In pirate stories, a parrot often sits on the**[ captain]**</sub><br>**tennis** 0.1264<br><sub>One famous tennis tournament in**[ London]**</sub> |
| L14 | **apple** 0.4365 ◦<br><sub>**[Bob]**</sub><br>**kangaroo** 0.4243 ◦<br><sub>Out in the dry Australian outback, a**[ kang]**</sub><br>**kangaroo** 0.4235 ◦<br><sub>Just after birth, a tiny**[ kang]**</sub> | **apple** 0.2829 ◦<br><sub>**[Bob]**</sub><br>**taxi** 0.1677 ◦<br><sub>In**[ London]**</sub><br>**parrot** 0.1322<br><sub>In pirate stories, a parrot often sits on the**[ captain]**</sub> |
| L21 | **cherry** 0.2869<br><sub>In spring, the cherry trees of**[ Japan]**</sub><br>**parrot** 0.2822<br><sub>In pirate stories, a parrot often sits on the**[ captain]**</sub><br>**checkers** 0.2795 ◦<br><sub>**[Jump]**</sub> | **trampoline** 0.1394<br><sub>Friends take turns bouncing on the trampoline and counting their**[ jumps]**</sub><br>**checkers** 0.1219 ◦<br><sub>**[Jump]**</sub><br>**apple** 0.1189 ◦<br><sub>**[Bob]**</sub> |
| L27 | **parrot** 0.3405<br><sub>In pirate stories, a parrot often sits on the**[ captain]**</sub><br>**apple** 0.3321 ◦<br><sub>**[Bob]**</sub><br>**checkers** 0.3142 ◦<br><sub>In**[ Britain]**</sub> | **trampoline** 0.1163<br><sub>Friends take turns bouncing on the trampoline and counting their**[ jumps]**</sub><br>**apple** 0.1027 ◦<br><sub>**[Bob]**</sub><br>**cherry** 0.1013<br><sub>In spring, the cherry trees of**[ Japan]**</sub> |

</details>

<details><summary><b>Bond</b> <sub>token 59 · position 58 · id 24537</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **golf** 0.3731 ◦<br><sub>An**[ astronaut]**</sub><br>**harmonica** 0.3731 ◦<br><sub>An**[ astronaut]**</sub><br>**archery** 0.3646 ◦<br><sub>In old legends,**[ heroes]**</sub> | **archery** 0.1300 ◦<br><sub>In old legends,**[ heroes]**</sub><br>**broccoli** 0.1235<br><sub>A cup of broccoli has as much vitamin**[ C]**</sub><br>**golf** 0.1178 ◦<br><sub>An**[ astronaut]**</sub> |
| L14 | **harmonica** 0.4163 ◦<br><sub>An**[ astronaut]**</sub><br>**golf** 0.4163 ◦<br><sub>An**[ astronaut]**</sub><br>**rocket** 0.4075 ●<br><sub>At the launch pad, a**[ rocket]**</sub> | **grape** 0.1437<br><sub>In a backyard arbor, a grape**[ vine]**</sub><br>**submarine** 0.1350<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**apple** 0.1326 ◦<br><sub>**[Bob]**</sub> |
| L21 | **submarine** 0.3330<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**cello** 0.2761<br><sub>On stage, the cello**[ player]**</sub><br>**boat** 0.2644 ●<br><sub>On a calm lake, a fishing**[ boat]**</sub> | **kangaroo** 0.1873<br><sub>Out in the dry Australian outback, a kangaroo**[ bounds]**</sub><br>**submarine** 0.1802<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**robin** 0.1421 ●<br><sub>Tilting its head, the**[ robin]**</sub> |
| L27 | **submarine** 0.2854<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**cello** 0.2581<br><sub>On stage, the cello**[ player]**</sub><br>**harmonica** 0.2337 ◦<br><sub>An astronaut**[ once]**</sub> | **submarine** 0.2063<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**golf** 0.1688 ◦<br><sub>An astronaut**[ once]**</sub><br>**harmonica** 0.1688 ◦<br><sub>An astronaut**[ once]**</sub> |

</details>

<details><summary><b>slipped</b> <sub>token 60 · position 59 · id 43578</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **canoe** 0.5923<br><sub>With gentle strokes, the canoe**[ slips]**</sub><br>**banana** 0.5436 ◦<br><sub>In cartoons, someone always**[ slips]**</sub><br>**monkey** 0.4614<br><sub>A playful monkey**[ leaps]**</sub> | **banana** 0.3796 ◦<br><sub>In cartoons, someone always**[ slips]**</sub><br>**canoe** 0.3665<br><sub>With gentle strokes, the canoe**[ slips]**</sub><br>**gymnastics** 0.2534<br><sub>Chalk on the hands keeps gymnastics athletes from**[ slipping]**</sub> |
| L14 | **canoe** 0.6433<br><sub>With gentle strokes, the canoe**[ slips]**</sub><br>**banana** 0.5607 ◦<br><sub>In cartoons, someone always**[ slips]**</sub><br>**motorcycle** 0.5199<br><sub>In heavy traffic, a motorcycle can**[ slip]**</sub> | **canoe** 0.4210<br><sub>With gentle strokes, the canoe**[ slips]**</sub><br>**banana** 0.3412 ◦<br><sub>In cartoons, someone always**[ slips]**</sub><br>**motorcycle** 0.2675<br><sub>In heavy traffic, a motorcycle can**[ slip]**</sub> |
| L21 | **canoe** 0.5804<br><sub>With gentle strokes, the canoe**[ slips]**</sub><br>**banana** 0.5145 ◦<br><sub>In cartoons, someone always**[ slips]**</sub><br>**motorcycle** 0.4666<br><sub>In heavy traffic, a motorcycle can**[ slip]**</sub> | **canoe** 0.4640<br><sub>With gentle strokes, the canoe**[ slips]**</sub><br>**banana** 0.4246 ◦<br><sub>In cartoons, someone always**[ slips]**</sub><br>**motorcycle** 0.3441<br><sub>In heavy traffic, a motorcycle can**[ slip]**</sub> |
| L27 | **canoe** 0.5975<br><sub>With gentle strokes, the canoe**[ slips]**</sub><br>**violin** 0.4958 ◦<br><sub>As the bow gl**[ides]**</sub><br>**banana** 0.4810 ◦<br><sub>In cartoons, someone always**[ slips]**</sub> | **canoe** 0.3942<br><sub>With gentle strokes, the canoe**[ slips]**</sub><br>**banana** 0.3206 ◦<br><sub>In cartoons, someone always**[ slips]**</sub><br>**motorcycle** 0.2284<br><sub>In heavy traffic, a motorcycle can**[ slip]**</sub> |

</details>

<details><summary><b>into</b> <sub>token 61 · position 60 · id 1139</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **penguin** 0.4967<br><sub>A hungry penguin dives deep**[ into]**</sub><br>**table** 0.4727 ◦<br><sub>Extra leaves slide**[ into]**</sub><br>**airplane** 0.4441<br><sub>Racing down the runway, the airplane lifts its nose and rises**[ into]**</sub> | **penguin** 0.2727<br><sub>A hungry penguin dives deep**[ into]**</sub><br>**table** 0.2708 ◦<br><sub>Extra leaves slide**[ into]**</sub><br>**harmonica** 0.2595<br><sub>An astronaut once carried a harmonica**[ into]**</sub> |
| L14 | **truck** 0.5680<br><sub>With a loud beep, the truck backs up slowly**[ into]**</sub><br>**penguin** 0.5636<br><sub>A hungry penguin dives deep**[ into]**</sub><br>**airplane** 0.5408<br><sub>Racing down the runway, the airplane lifts its nose and rises**[ into]**</sub> | **truck** 0.3486<br><sub>With a loud beep, the truck backs up slowly**[ into]**</sub><br>**penguin** 0.3087<br><sub>A hungry penguin dives deep**[ into]**</sub><br>**airplane** 0.2935<br><sub>Racing down the runway, the airplane lifts its nose and rises**[ into]**</sub> |
| L21 | **truck** 0.5012<br><sub>With a loud beep, the truck backs up slowly**[ into]**</sub><br>**penguin** 0.4164<br><sub>A hungry penguin dives deep**[ into]**</sub><br>**table** 0.4089 ◦<br><sub>Extra leaves slide**[ into]**</sub> | **truck** 0.3483<br><sub>With a loud beep, the truck backs up slowly**[ into]**</sub><br>**table** 0.2598 ◦<br><sub>Extra leaves slide**[ into]**</sub><br>**harmonica** 0.2388<br><sub>An astronaut once carried a harmonica**[ into]**</sub> |
| L27 | **truck** 0.4595<br><sub>With a loud beep, the truck backs up slowly**[ into]**</sub><br>**penguin** 0.4285 ◦<br><sub>Like a tiny waiter**[ in]**</sub><br>**tiger** 0.4113<br><sub>A tiger moves quietly**[ through]**</sub> | **truck** 0.2473<br><sub>With a loud beep, the truck backs up slowly**[ into]**</sub><br>**penguin** 0.2151 ◦<br><sub>Like a tiny waiter**[ in]**</sub><br>**harmonica** 0.1570<br><sub>An astronaut once carried a harmonica**[ into]**</sub> |

</details>

<details><summary><b>the</b> <sub>token 62 · position 61 · id 279</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **penguin** 0.6486<br><sub>A hungry penguin dives deep into**[ the]**</sub><br>**submarine** 0.6222<br><sub>Deep below the ocean waves, a submarine travels quietly through**[ the]**</sub><br>**hippo** 0.6018<br><sub>A wild hippo spends its days in**[ the]**</sub> | **submarine** 0.2150<br><sub>Deep below the ocean waves, a submarine travels quietly through**[ the]**</sub><br>**penguin** 0.2098<br><sub>A hungry penguin dives deep into**[ the]**</sub><br>**trumpet** 0.1988 ◦<br><sub>Buzzing lips against**[ the]**</sub> |
| L14 | **tiger** 0.6422<br><sub>A tiger moves quietly through**[ the]**</sub><br>**penguin** 0.6387<br><sub>A hungry penguin dives deep into**[ the]**</sub><br>**hippo** 0.6254<br><sub>A wild hippo spends its days in**[ the]**</sub> | **tiger** 0.2286<br><sub>A tiger moves quietly through**[ the]**</sub><br>**hippo** 0.2237<br><sub>A wild hippo spends its days in**[ the]**</sub><br>**penguin** 0.2233<br><sub>A hungry penguin dives deep into**[ the]**</sub> |
| L21 | **penguin** 0.4965 ◦<br><sub>Like a tiny waiter in**[ a]**</sub><br>**van** 0.4752 ◦<br><sub>Rows of seats in**[ the]**</sub><br>**tiger** 0.4712<br><sub>A tiger moves quietly through**[ the]**</sub> | **saxophone** 0.2860<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**penguin** 0.2825 ◦<br><sub>Like a tiny waiter in**[ a]**</sub><br>**van** 0.2523 ◦<br><sub>The sliding door of**[ the]**</sub> |
| L27 | **penguin** 0.4037 ◦<br><sub>Like a tiny waiter in**[ a]**</sub><br>**tiger** 0.3690<br><sub>A tiger moves quietly through**[ the]**</sub><br>**gymnastics** 0.3625 ◦<br><sub>Soft blue mats cover the floor of**[ the]**</sub> | **penguin** 0.2813 ◦<br><sub>Like a tiny waiter in**[ a]**</sub><br>**saxophone** 0.2360<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**tiger** 0.2130<br><sub>A tiger moves quietly through**[ the]**</sub> |

</details>

<details><summary><b>high</b> <sub>token 63 · position 62 · id 1579</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **shelf** 0.5507 ◦<br><sub>Grown-ups place breakable things on a**[ high]**</sub><br>**chair** 0.5342 ◦<br><sub>A tall**[ high]**</sub><br>**swimming** 0.5168 ◦<br><sub>Lifeguards watch from**[ high]**</sub> | **skiing** 0.3685 ◦<br><sub>**[High]**</sub><br>**airplane** 0.3685 ◦<br><sub>**[High]**</sub><br>**panda** 0.3685 ◦<br><sub>**[High]**</sub> |
| L14 | **chair** 0.6322 ◦<br><sub>A tall**[ high]**</sub><br>**swimming** 0.6167 ◦<br><sub>Lifeguards watch from**[ high]**</sub><br>**shelf** 0.5600 ◦<br><sub>Grown-ups place breakable things on a**[ high]**</sub> | **skiing** 0.5329 ◦<br><sub>**[High]**</sub><br>**airplane** 0.5329 ◦<br><sub>**[High]**</sub><br>**panda** 0.5329 ◦<br><sub>**[High]**</sub> |
| L21 | **chair** 0.5999 ◦<br><sub>A tall**[ high]**</sub><br>**swimming** 0.5178 ◦<br><sub>Lifeguards watch from**[ high]**</sub><br>**owl** 0.5107<br><sub>Barns on quiet farms often shelter an owl**[ high]**</sub> | **chair** 0.6216 ◦<br><sub>A tall**[ high]**</sub><br>**airplane** 0.5843 ◦<br><sub>**[High]**</sub><br>**skiing** 0.5843 ◦<br><sub>**[High]**</sub> |
| L27 | **chair** 0.5382 ◦<br><sub>A tall**[ high]**</sub><br>**panda** 0.4320 ◦<br><sub>**[High]**</sub><br>**skiing** 0.4320 ◦<br><sub>**[High]**</sub> | **chair** 0.5156 ◦<br><sub>A tall**[ high]**</sub><br>**airplane** 0.4568 ◦<br><sub>**[High]**</sub><br>**skiing** 0.4568 ◦<br><sub>**[High]**</sub> |

</details>

<details><summary><b>-st</b> <sub>token 64 · position 63 · id 5594</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **strawberry** 0.4896 ◦<br><sub>At pick-your**[-]**</sub><br>**owl** 0.4809<br><sub>An owl hoots softly from the**[ t]**</sub><br>**baseball** 0.4660<br><sub>A leather glove helps a baseball fielder catch a fast**[-f]**</sub> | **karate** 0.2879<br><sub>On the islands of Okinawa, karate began hundreds**[ of]**</sub><br>**strawberry** 0.2872 ◦<br><sub>At pick-your**[-]**</sub><br>**baseball** 0.2591<br><sub>A leather glove helps a baseball fielder catch a fast**[-f]**</sub> |
| L14 | **truck** 0.4902 ◦<br><sub>Drivers of a long**[-h]**</sub><br>**ambulance** 0.4730<br><sub>An ambulance has flashing red lights and a loud**[ s]**</sub><br>**puzzle** 0.4693 ◦<br><sub>Grandma keeps a half**[-f]**</sub> | **baseball** 0.3070<br><sub>A leather glove helps a baseball fielder catch a fast**[-f]**</sub><br>**puzzle** 0.2961 ◦<br><sub>Grandma keeps a half**[-f]**</sub><br>**truck** 0.2806 ◦<br><sub>Drivers of a long**[-h]**</sub> |
| L21 | **potato** 0.5665<br><sub>Under the thin skin, a potato is pale and**[ st]**</sub><br>**tractor** 0.5580<br><sub>Slow but mighty, the tractor drags**[ st]**</sub><br>**scooter** 0.5171<br><sub>Along the boardwalk, a scooter zips past people**[ st]**</sub> | **potato** 0.5519<br><sub>Under the thin skin, a potato is pale and**[ st]**</sub><br>**tractor** 0.5347<br><sub>Slow but mighty, the tractor drags**[ st]**</sub><br>**scooter** 0.4943<br><sub>Along the boardwalk, a scooter zips past people**[ st]**</sub> |
| L27 | **tractor** 0.3879<br><sub>Slow but mighty, the tractor drags**[ st]**</sub><br>**potato** 0.3856<br><sub>Under the thin skin, a potato is pale and**[ st]**</sub><br>**scooter** 0.3850<br><sub>Along the boardwalk, a scooter zips past people**[ st]**</sub> | **tractor** 0.3661<br><sub>Slow but mighty, the tractor drags**[ st]**</sub><br>**potato** 0.3465<br><sub>Under the thin skin, a potato is pale and**[ st]**</sub><br>**scooter** 0.3373<br><sub>Along the boardwalk, a scooter zips past people**[ st]**</sub> |

</details>

<details><summary><b>akes</b> <sub>token 65 · position 64 · id 2094</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **chair** 0.3558 ◦<br><sub>Kings once sat on a**[ fancy]**</sub><br>**banjo** 0.3237<br><sub>On a front porch in the countryside, an old banjo plays a**[ lively]**</sub><br>**truck** 0.3157 ◦<br><sub>Long-h**[aul]**</sub> | **truck** 0.1904 ◦<br><sub>Long-h**[aul]**</sub><br>**chair** 0.1672 ◦<br><sub>Kings once sat on a**[ fancy]**</sub><br>**saxophone** 0.1556 ◦<br><sub>On late**[-night]**</sub> |
| L14 | **truck** 0.3665 ◦<br><sub>Drivers of a long-h**[aul]**</sub><br>**gymnastics** 0.3611 ●<br><sub>Soft blue mats cover the floor of the gymn**[astics]**</sub><br>**banjo** 0.3598<br><sub>On a front porch in the countryside, an old banjo plays a**[ lively]**</sub> | **truck** 0.2065 ◦<br><sub>Long-h**[aul]**</sub><br>**truck** 0.2055 ◦<br><sub>Drivers of a long-h**[aul]**</sub><br>**surfing** 0.1761 ◦<br><sub>Some big**[-wave]**</sub> |
| L21 | **penguin** 0.3295 ◦<br><sub>Like a tiny waiter in**[ a]**</sub><br>**piano** 0.2999 ◦<br><sub>Inside a**[ grand]**</sub><br>**gorilla** 0.2840 ◦<br><sub>Deep in the mist**[y]**</sub> | **penguin** 0.1903 ◦<br><sub>Like a tiny waiter in**[ a]**</sub><br>**saxophone** 0.1788<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**harmonica** 0.1780 ◦<br><sub>In blues clubs**[,]**</sub> |
| L27 | **piano** 0.2928 ◦<br><sub>Inside a**[ grand]**</sub><br>**penguin** 0.2808 ◦<br><sub>Like a tiny waiter in**[ a]**</sub><br>**harp** 0.2774 ◦<br><sub>In a**[ grand]**</sub> | **penguin** 0.2036 ◦<br><sub>Like a tiny waiter in**[ a]**</sub><br>**piano** 0.1688 ◦<br><sub>Inside a**[ grand]**</sub><br>**harp** 0.1552 ◦<br><sub>In a**[ grand]**</sub> |

</details>

<details><summary><b>poker</b> <sub>token 66 · position 65 · id 21481</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **chess** 0.5227 ●<br><sub>In quiet parks, old friends play**[ chess]**</sub><br>**golf** 0.5057 ●<br><sub>An astronaut once hit a**[ golf]**</sub><br>**golf** 0.4934 ●<br><sub>Grandpa rides a little cart around the**[ golf]**</sub> | **dominoes** 0.2326<br><sub>In many homes, a box of dominoes waits in the**[ game]**</sub><br>**chess** 0.2012 ●<br><sub>In quiet parks, old friends play**[ chess]**</sub><br>**golf** 0.1843 ●<br><sub>An astronaut once hit a**[ golf]**</sub> |
| L14 | **chess** 0.5485 ●<br><sub>In quiet parks, old friends play**[ chess]**</sub><br>**soccer** 0.5402 ●<br><sub>Parents cheer from folding seats along the**[ soccer]**</sub><br>**chess** 0.5394 ●<br><sub>Uncles and nieces play**[ chess]**</sub> | **golf** 0.1890 ●<br><sub>An astronaut once hit a**[ golf]**</sub><br>**chess** 0.1767 ●<br><sub>In quiet parks, old friends play**[ chess]**</sub><br>**boat** 0.1606 ◦<br><sub>On a calm lake, a**[ fishing]**</sub> |
| L21 | **basketball** 0.4357 ●<br><sub>A long shot from far away scores three points in a**[ basketball]**</sub><br>**checkers** 0.4283 ●<br><sub>In cozy game cafes, friends sip cocoa over a long check**[ers]**</sub><br>**soccer** 0.4248 ●<br><sub>Parents cheer from folding seats along the**[ soccer]**</sub> | **checkers** 0.1876 ●<br><sub>In cozy game cafes, friends sip cocoa over a long check**[ers]**</sub><br>**dominoes** 0.1671 ●<br><sub>Grandparents teach the grandchildren to count dots while playing domino**[es]**</sub><br>**dominoes** 0.1592 ●<br><sub>On park benches in the sun, neighbors slap down domino**[es]**</sub> |
| L27 | **checkers** 0.4338 ●<br><sub>In cozy game cafes, friends sip cocoa over a long check**[ers]**</sub><br>**basketball** 0.4173 ●<br><sub>A long shot from far away scores three points in a**[ basketball]**</sub><br>**soccer** 0.3983 ●<br><sub>Only the goalkeeper may catch the ball with hands during a**[ soccer]**</sub> | **checkers** 0.2009 ●<br><sub>In cozy game cafes, friends sip cocoa over a long check**[ers]**</sub><br>**table** 0.1594 ◦<br><sub>In the**[ dining]**</sub><br>**dominoes** 0.1562 ●<br><sub>Grandparents teach the grandchildren to count dots while playing domino**[es]**</sub> |

</details>

<details><summary><b>game</b> <sub>token 67 · position 66 · id 1847</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **dominoes** 0.5876<br><sub>In many homes, a box of dominoes waits in the**[ game]**</sub><br>**checkers** 0.4710<br><sub>In cozy game cafes, friends sip cocoa over a long checkers**[ match]**</sub><br>**baseball** 0.4500<br><sub>A baseball**[ game]**</sub> | **dominoes** 0.4222<br><sub>In many homes, a box of dominoes waits in the**[ game]**</sub><br>**checkers** 0.2200<br><sub>In cozy game cafes, friends sip cocoa over a long checkers**[ match]**</sub><br>**chess** 0.2036<br><sub>Trapping the king so it cannot escape is how a chess**[ game]**</sub> |
| L14 | **baseball** 0.4355<br><sub>A baseball**[ game]**</sub><br>**dominoes** 0.4348<br><sub>In many homes, a box of dominoes waits in the**[ game]**</sub><br>**checkers** 0.4331<br><sub>In cozy game cafes, friends sip cocoa over a long checkers**[ match]**</sub> | **dominoes** 0.2151<br><sub>In many homes, a box of dominoes waits in the**[ game]**</sub><br>**doll** 0.1792<br><sub>A favorite doll often joins pretend tea**[ parties]**</sub><br>**volleyball** 0.1700<br><sub>A gym teacher invented volleyball as a gentle indoor**[ game]**</sub> |
| L21 | **chair** 0.4435<br><sub>At birthday parties, kids walk around in musical chair**[ games]**</sub><br>**checkers** 0.3855<br><sub>In cozy game cafes, friends sip cocoa over a long checkers**[ match]**</sub><br>**basketball** 0.3784<br><sub>A long shot from far away scores three points in a basketball**[ game]**</sub> | **chair** 0.3103<br><sub>At birthday parties, kids walk around in musical chair**[ games]**</sub><br>**marbles** 0.2254 ◦<br><sub>Ancient Egyptian children played**[ games]**</sub><br>**volleyball** 0.2182<br><sub>A gym teacher invented volleyball as a gentle indoor**[ game]**</sub> |
| L27 | **chair** 0.4159<br><sub>At birthday parties, kids walk around in musical chair**[ games]**</sub><br>**karate** 0.4023 ◦<br><sub>In a quiet practice**[ hall]**</sub><br>**harp** 0.3937 ◦<br><sub>In a grand concert**[ hall]**</sub> | **chair** 0.2625<br><sub>At birthday parties, kids walk around in musical chair**[ games]**</sub><br>**checkers** 0.1726 ◦<br><sub>Rainy afternoons at the cabin often mean long**[ games]**</sub><br>**volleyball** 0.1695<br><sub>A gym teacher invented volleyball as a gentle indoor**[ game]**</sub> |

</details>

<details><summary><b>,</b> <sub>token 68 · position 67 · id 11</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **swan** 0.4855<br><sub>Before takeoff, a swan runs across the water**[,]**</sub><br>**dominoes** 0.4623<br><sub>On park benches in the sun, neighbors slap down dominoes**[ and]**</sub><br>**checkers** 0.4494<br><sub>In cozy game cafes, friends sip cocoa over a long checkers match**[.]**</sub> | **swan** 0.1884<br><sub>Before takeoff, a swan runs across the water**[,]**</sub><br>**rocket** 0.1831<br><sub>With a mighty roar, the rocket blasts off**[ and]**</sub><br>**flute** 0.1676 ◦<br><sub>A player blows across the hole**[,]**</sub> |
| L14 | **swan** 0.4260<br><sub>Before takeoff, a swan runs across the water**[,]**</sub><br>**rocket** 0.4162<br><sub>At the launch pad, a rocket stands upright**[,]**</sub><br>**airplane** 0.4108 ◦<br><sub>Racing down the runway**[,]**</sub> | **rocket** 0.1974<br><sub>At the launch pad, a rocket stands upright**[,]**</sub><br>**swan** 0.1846<br><sub>Before takeoff, a swan runs across the water**[,]**</sub><br>**swan** 0.1825<br><sub>Snowy white feathers cover the swan**[,]**</sub> |
| L21 | **airplane** 0.4069 ◦<br><sub>Racing down the runway**[,]**</sub><br>**rocket** 0.3316<br><sub>At the launch pad, a rocket stands upright**[,]**</sub><br>**rhino** 0.3279<br><sub>Keepers gently scratch the rhino behind its ears**[,]**</sub> | **airplane** 0.2550 ◦<br><sub>Racing down the runway**[,]**</sub><br>**tiger** 0.1957<br><sub>A tiger moves quietly through the tall grass on soft padded feet**[.]**</sub><br>**carrot** 0.1759<br><sub>A raw carrot crunches loudly**[,]**</sub> |
| L27 | **airplane** 0.3588 ◦<br><sub>Racing down the runway**[,]**</sub><br>**eagle** 0.2900 ◦<br><sub>High on a rocky cliff**[,]**</sub><br>**taxi** 0.2814<br><sub>In pretend play, one child drives the taxi**[ while]**</sub> | **airplane** 0.2390 ◦<br><sub>Racing down the runway**[,]**</sub><br>**panda** 0.1495<br><sub>A newborn panda is pink and tiny**[,]**</sub><br>**marbles** 0.1471<br><sub>Friends trade marbles at recess**[,]**</sub> |

</details>

<details><summary><b>his</b> <sub>token 69 · position 68 · id 813</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **penguin** 0.4645<br><sub>Cartoons often show the penguin sliding down snowy hills with**[ its]**</sub><br>**ostrich** 0.4587<br><sub>On some farms, an ostrich wanders a large fenced field with**[ its]**</sub><br>**golf** 0.4571<br><sub>Grandpa rides a little cart around the golf course with**[ his]**</sub> | **golf** 0.2545<br><sub>Grandpa rides a little cart around the golf course with**[ his]**</sub><br>**ostrich** 0.2184<br><sub>On some farms, an ostrich wanders a large fenced field with**[ its]**</sub><br>**ostrich** 0.2055<br><sub>An ostrich spreads its wings to keep**[ its]**</sub> |
| L14 | **swan** 0.5066<br><sub>Snowy white feathers cover the swan, and**[ its]**</sub><br>**penguin** 0.4906<br><sub>Cartoons often show the penguin sliding down snowy hills with**[ its]**</sub><br>**eagle** 0.4824<br><sub>Diving fast, the eagle snatches a fish from the river with**[ its]**</sub> | **swan** 0.2581<br><sub>Snowy white feathers cover the swan, and**[ its]**</sub><br>**penguin** 0.2349<br><sub>Cartoons often show the penguin sliding down snowy hills with**[ its]**</sub><br>**eagle** 0.2121<br><sub>Diving fast, the eagle snatches a fish from the river with**[ its]**</sub> |
| L21 | **chess** 0.3923<br><sub>At big tournaments, chess players sit silently with**[ a]**</sub><br>**yo-yo** 0.3918 ◦<br><sub>Dad dusts off**[ his]**</sub><br>**swan** 0.3715<br><sub>Snowy white feathers cover the swan, and**[ its]**</sub> | **yo-yo** 0.2151 ◦<br><sub>Dad dusts off**[ his]**</sub><br>**cherry** 0.2054<br><sub>Some people can tie a cherry stem into a knot with**[ their]**</sub><br>**chess** 0.1671<br><sub>At big tournaments, chess players sit silently**[ with]**</sub> |
| L27 | **chess** 0.3039<br><sub>At big tournaments, chess players sit silently with**[ a]**</sub><br>**swan** 0.2844 ◦<br><sub>Black feathers and**[ a]**</sub><br>**chess** 0.2844<br><sub>At big tournaments, chess players sit silently**[ with]**</sub> | **chess** 0.1480<br><sub>At big tournaments, chess players sit silently with**[ a]**</sub><br>**cherry** 0.1440<br><sub>Some people can tie a cherry stem into a knot with**[ their]**</sub><br>**yo-yo** 0.1424 ◦<br><sub>Dad dusts off**[ his]**</sub> |

</details>

<details><summary><b>eyes</b> <sub>token 70 · position 69 · id 6548</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **hippo** 0.6192<br><sub>To stay cool, a hippo rests in the water with only its**[ eyes]**</sub><br>**owl** 0.5441<br><sub>An owl has big round**[ eyes]**</sub><br>**onion** 0.4878<br><sub>Chopping an onion releases a gas that makes people's**[ eyes]**</sub> | **hippo** 0.4720<br><sub>To stay cool, a hippo rests in the water with only its**[ eyes]**</sub><br>**owl** 0.3892<br><sub>An owl has big round**[ eyes]**</sub><br>**onion** 0.3463<br><sub>Chopping an onion releases a gas that makes people's**[ eyes]**</sub> |
| L14 | **zebra** 0.5344<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**doll** 0.5198<br><sub>Some kinds of doll have**[ eyes]**</sub><br>**owl** 0.5135<br><sub>An owl has big round**[ eyes]**</sub> | **zebra** 0.3657<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**owl** 0.3400<br><sub>An owl has big round**[ eyes]**</sub><br>**onion** 0.3298<br><sub>Chopping an onion releases a gas that makes people's**[ eyes]**</sub> |
| L21 | **zebra** 0.4889<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**owl** 0.4168<br><sub>An owl has big round**[ eyes]**</sub><br>**doll** 0.4167<br><sub>Some kinds of doll have**[ eyes]**</sub> | **zebra** 0.4286<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**owl** 0.3798<br><sub>An owl has big round**[ eyes]**</sub><br>**doll** 0.3757<br><sub>Some kinds of doll have**[ eyes]**</sub> |
| L27 | **zebra** 0.3617<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**owl** 0.3166<br><sub>An owl has big round**[ eyes]**</sub><br>**doll** 0.3110<br><sub>Some kinds of doll have**[ eyes]**</sub> | **zebra** 0.2938<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**doll** 0.2456<br><sub>Some kinds of doll have**[ eyes]**</sub><br>**owl** 0.2404<br><sub>An owl has big round**[ eyes]**</sub> |

</details>

<details><summary><b>locked</b> <sub>token 71 · position 70 · id 16447</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **zebra** 0.3102<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**hippo** 0.2975<br><sub>To stay cool, a hippo rests in the water with only its**[ eyes]**</sub><br>**trampoline** 0.2831<br><sub>A trampoline is a stretchy mat held**[ tight]**</sub> | **hippo** 0.2082<br><sub>To stay cool, a hippo rests in the water with only its**[ eyes]**</sub><br>**owl** 0.1675<br><sub>An owl has big round**[ eyes]**</sub><br>**zebra** 0.1635<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub> |
| L14 | **zebra** 0.3896<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**zebra** 0.3653<br><sub>All day long the zebra nibbles grass and keeps an eye**[ out]**</sub><br>**duck** 0.3519<br><sub>Water rolls right off a duck because its feathers are**[ coated]**</sub> | **duck** 0.2290<br><sub>Water rolls right off a duck because its feathers are**[ coated]**</sub><br>**shelf** 0.2067<br><sub>A shelf is a flat board**[ fixed]**</sub><br>**zebra** 0.1963<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub> |
| L21 | **zebra** 0.3775<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**zebra** 0.3036<br><sub>All day long the zebra nibbles grass and keeps an eye**[ out]**</sub><br>**robin** 0.3008<br><sub>Tilting its head, the robin**[ listens]**</sub> | **zebra** 0.2620<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**shelf** 0.1759<br><sub>A shelf is a flat board**[ fixed]**</sub><br>**zebra** 0.1697<br><sub>All day long the zebra nibbles grass and keeps an eye**[ out]**</sub> |
| L27 | **robin** 0.3819<br><sub>Tilting its head, the robin**[ listens]**</sub><br>**lion** 0.3666<br><sub>The sandy golden fur of a lion**[ blends]**</sub><br>**owl** 0.3594 ◦<br><sub>Campers**[ listen]**</sub> | **zebra** 0.1818<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**robin** 0.1677<br><sub>Tilting its head, the robin**[ listens]**</sub><br>**lion** 0.1565<br><sub>The sandy golden fur of a lion**[ blends]**</sub> |

</details>

<details><summary><b>onto</b> <sub>token 72 · position 71 · id 8800</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **zebra** 0.3577<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**duck** 0.3518<br><sub>Tipping upside down, a duck reaches**[ for]**</sub><br>**eagle** 0.3482<br><sub>From far up in the sky, an eagle can**[ spot]**</sub> | **zebra** 0.2285<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub><br>**eagle** 0.1829<br><sub>From far up in the sky, an eagle can**[ spot]**</sub><br>**hippo** 0.1746<br><sub>To stay cool, a hippo rests in the water with only its**[ eyes]**</sub> |
| L14 | **rocket** 0.4210<br><sub>With a mighty roar, the rocket blasts off and climbs**[ toward]**</sub><br>**zebra** 0.4111<br><sub>All day long the zebra nibbles grass and keeps an eye out**[ for]**</sub><br>**eagle** 0.3852<br><sub>Near rivers and lakes, an eagle watches**[ the]**</sub> | **zebra** 0.2074<br><sub>All day long the zebra nibbles grass and keeps an eye out**[ for]**</sub><br>**rocket** 0.1836<br><sub>With a mighty roar, the rocket blasts off and climbs**[ toward]**</sub><br>**zebra** 0.1781<br><sub>All day long the zebra nibbles grass and keeps an**[ eye]**</sub> |
| L21 | **kite** 0.2825 ◦<br><sub>A long tail of ribbons trails**[ behind]**</sub><br>**owl** 0.2806<br><sub>An owl hoots softly from the treetops to call**[ to]**</sub><br>**harp** 0.2742<br><sub>In a grand concert hall, the golden harp stands**[ beside]**</sub> | **zebra** 0.1442<br><sub>All day long the zebra nibbles grass and keeps an eye out**[ for]**</sub><br>**owl** 0.1366 ◦<br><sub>In many stories,**[ the]**</sub><br>**lion** 0.1366 ◦<br><sub>In many stories,**[ the]**</sub> |
| L27 | **trumpet** 0.2899<br><sub>Fanfares on a shiny trumpet**[ announce]**</sub><br>**harp** 0.2852<br><sub>In a grand concert hall, the golden harp stands**[ beside]**</sub><br>**kite** 0.2845 ◦<br><sub>A long tail of ribbons trails**[ behind]**</sub> | **parrot** 0.1049<br><sub>At the pet shop, a talking parrot gre**[ets]**</sub><br>**kite** 0.1022 ◦<br><sub>A long tail of ribbons trails**[ behind]**</sub><br>**swan** 0.1014<br><sub>In a famous ballet, every swan**[ is]**</sub> |

</details>

<details><summary><b>the</b> <sub>token 73 · position 72 · id 279</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **potato** 0.5667<br><sub>At the fair, kids hop in a potato sack race toward**[ the]**</sub><br>**bowling** 0.5579<br><sub>At the bowling alley, rows of glossy wooden lanes stretch toward**[ the]**</sub><br>**penguin** 0.5479<br><sub>A hungry penguin dives deep into**[ the]**</sub> | **potato** 0.2043<br><sub>At the fair, kids hop in a potato sack race toward**[ the]**</sub><br>**bowling** 0.1873<br><sub>At the bowling alley, rows of glossy wooden lanes stretch toward**[ the]**</sub><br>**trumpet** 0.1866 ◦<br><sub>Buzzing lips against**[ the]**</sub> |
| L14 | **owl** 0.5266 ◦<br><sub>Campers listen quietly for**[ the]**</sub><br>**van** 0.5167 ◦<br><sub>Kids race outside when they hear**[ the]**</sub><br>**harp** 0.5129<br><sub>In a grand concert hall, the golden harp stands beside**[ the]**</sub> | **saxophone** 0.1707<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**flamingo** 0.1698<br><sub>The pink color of a flamingo comes from**[ the]**</sub><br>**owl** 0.1392 ◦<br><sub>Campers listen quietly for**[ the]**</sub> |
| L21 | **harp** 0.3875<br><sub>In a grand concert hall, the golden harp stands beside**[ the]**</sub><br>**kite** 0.3761 ◦<br><sub>A long tail of ribbons trails behind**[ the]**</sub><br>**soccer** 0.3747 ◦<br><sub>On Saturday mornings, kids in bright jerseys chase**[ the]**</sub> | **kite** 0.1698 ◦<br><sub>A long tail of ribbons trails behind**[ the]**</sub><br>**taxi** 0.1662<br><sub>Inside the taxi,**[ a]**</sub><br>**accordion** 0.1634<br><sub>Straps hold the heavy accordion against the chest of**[ the]**</sub> |
| L27 | **taxi** 0.3078<br><sub>Inside the taxi,**[ a]**</sub><br>**lamp** 0.3016 ◦<br><sub>On the desk,**[ a]**</sub><br>**kite** 0.2999 ◦<br><sub>A long tail of ribbons trails behind**[ the]**</sub> | **taxi** 0.1464<br><sub>Inside the taxi,**[ a]**</sub><br>**kite** 0.1405 ◦<br><sub>A long tail of ribbons trails behind**[ the]**</sub><br>**basketball** 0.1373 ◦<br><sub>Fans leap up when**[ a]**</sub> |

</details>

<details><summary><b>en</b> <sub>token 74 · position 73 · id 665</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **doll** 0.4362 ◦<br><sub>Grandmothers often pass down a**[ tre]**</sub><br>**banjo** 0.4333<br><sub>In bluegrass bands, the banjo plays alongside a**[ f]**</sub><br>**carrot** 0.4300<br><sub>A carrot is long, pointed, and bright orange with**[ fe]**</sub> | **camel** 0.1794<br><sub>The camel is at home in hot, dry**[ des]**</sub><br>**carrot** 0.1789<br><sub>A carrot is long, pointed, and bright orange with**[ fe]**</sub><br>**banjo** 0.1762<br><sub>In bluegrass bands, the banjo plays alongside a**[ f]**</sub> |
| L14 | **swan** 0.4119 ◦<br><sub>Among the reeds at the edge of the river, a**[ sw]**</sub><br>**owl** 0.4055 ◦<br><sub>Campers listen quietly for the**[ h]**</sub><br>**watermelon** 0.4043 ◦<br><sub>The**[ he]**</sub> | **koala** 0.1770<br><sub>When awake, the koala nibbles**[ e]**</sub><br>**doll** 0.1720 ◦<br><sub>Grandmothers often pass down a**[ tre]**</sub><br>**carrot** 0.1689<br><sub>A carrot is long, pointed, and bright orange with**[ fe]**</sub> |
| L21 | **canoe** 0.2185<br><sub>On a quiet river, a canoe glides past**[ re]**</sub><br>**saxophone** 0.2049<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**tennis** 0.2018<br><sub>Scoring in tennis uses odd words like love,**[ de]**</sub> | **lion** 0.1684 ◦<br><sub>Inside its large zoo**[ enclosure]**</sub><br>**dominoes** 0.1610 ◦<br><sub>Players match the dots on the**[ ends]**</sub><br>**bowling** 0.1585 ◦<br><sub>Ten white pins with red stripes stand at the**[ end]**</sub> |
| L27 | **lion** 0.1824<br><sub>Inside its large zoo enclosure, the lion**[ n]**</sub><br>**peach** 0.1823 ◦<br><sub>A smooth**[ n]**</sub><br>**parrot** 0.1759<br><sub>A parrot uses its**[ be]**</sub> | **panda** 0.1081<br><sub>Zoos give the panda a leafy yard with climbing frames and a cool**[ den]**</sub><br>**lion** 0.1078 ◦<br><sub>Inside its large zoo**[ enclosure]**</sub><br>**dominoes** 0.1028 ◦<br><sub>Players match the dots on the**[ ends]**</sub> |

</details>

<details><summary><b>igmatic</b> <sub>token 75 · position 74 · id 99830</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **monkey** 0.4210 ◦<br><sub>In many cartoons, a cheek**[y]**</sub><br>**flamingo** 0.4103<br><sub>The neck of a flamingo bends into a**[ graceful]**</sub><br>**monkey** 0.3847 ◦<br><sub>Nimble hands and a**[ curious]**</sub> | **monkey** 0.1960 ◦<br><sub>Nimble hands and a**[ curious]**</sub><br>**monkey** 0.1950 ◦<br><sub>In many cartoons, a cheek**[y]**</sub><br>**flamingo** 0.1393<br><sub>The neck of a flamingo bends into a**[ graceful]**</sub> |
| L14 | **monkey** 0.4479 ◦<br><sub>In many cartoons, a cheek**[y]**</sub><br>**gorilla** 0.3947 ◦<br><sub>Deep in the mist**[y]**</sub><br>**robin** 0.3875 ◦<br><sub>Gardeners smile when a**[ friendly]**</sub> | **monkey** 0.1846 ◦<br><sub>In many cartoons, a cheek**[y]**</sub><br>**gorilla** 0.1505 ◦<br><sub>Deep in the mist**[y]**</sub><br>**ambulance** 0.1480 ◦<br><sub>On**[ remote]**</sub> |
| L21 | **monkey** 0.3013 ◦<br><sub>In many cartoons, a cheek**[y]**</sub><br>**accordion** 0.2689<br><sub>Straps hold the heavy accordion against the chest of**[ the]**</sub><br>**chess** 0.2569 ◦<br><sub>A computer first beat**[ the]**</sub> | **accordion** 0.1559<br><sub>Straps hold the heavy accordion against the chest of**[ the]**</sub><br>**canoe** 0.1404 ◦<br><sub>With gentle strokes,**[ the]**</sub><br>**monkey** 0.1382 ◦<br><sub>In many cartoons, a cheek**[y]**</sub> |
| L27 | **monkey** 0.2601 ◦<br><sub>In many cartoons, a cheek**[y]**</sub><br>**yo-yo** 0.2302 ◦<br><sub>A**[ famous]**</sub><br>**swan** 0.2288<br><sub>In a famous ballet, every swan is played by**[ a]**</sub> | **accordion** 0.1375<br><sub>Straps hold the heavy accordion against the chest of**[ the]**</sub><br>**swan** 0.1351<br><sub>In a famous ballet, every swan is played by**[ a]**</sub><br>**yo-yo** 0.1285 ◦<br><sub>A**[ famous]**</sub> |

</details>

<details><summary><b>villain</b> <sub>token 76 · position 75 · id 40148</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **badminton** 0.3920 ◦<br><sub>Cousins laugh while chasing the**[ bad]**</sub><br>**archery** 0.3847 ◦<br><sub>In old legends,**[ heroes]**</sub><br>**parrot** 0.3802<br><sub>In pirate stories, a parrot often sits on the**[ captain]**</sub> | **badminton** 0.2862 ◦<br><sub>Cousins laugh while chasing the**[ bad]**</sub><br>**badminton** 0.1926 ◦<br><sub>Feathers make the**[ bad]**</sub><br>**monkey** 0.1524<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub> |
| L14 | **basketball** 0.4011<br><sub>Fans leap up when a basketball**[ star]**</sub><br>**archery** 0.3942 ◦<br><sub>In old legends,**[ heroes]**</sub><br>**eagle** 0.3889<br><sub>From far up in the sky, an eagle can spot a tiny**[ rabbit]**</sub> | **flamingo** 0.1538<br><sub>The pink color of a flamingo comes from the tiny**[ shrimp]**</sub><br>**badminton** 0.1444 ◦<br><sub>Cousins laugh while chasing the**[ bad]**</sub><br>**checkers** 0.1424 ◦<br><sub>Jumping over an**[ opponent]**</sub> |
| L21 | **bowling** 0.2517<br><sub>At the bowling alley, rows of glossy wooden lanes stretch toward the**[ pins]**</sub><br>**eagle** 0.2476<br><sub>From far up in the sky, an eagle can spot a tiny**[ rabbit]**</sub><br>**basketball** 0.2425<br><sub>Fans leap up when a basketball**[ star]**</sub> | **tennis** 0.1407<br><sub>One famous tennis**[ tournament]**</sub><br>**carrot** 0.1329<br><sub>A raw carrot crunches loudly,**[ while]**</sub><br>**sandcastle** 0.1274 ◦<br><sub>Parents snap photos of the proud**[ builders]**</sub> |
| L27 | **chess** 0.2493<br><sub>At big tournaments, chess players sit**[ silently]**</sub><br>**bowling** 0.2458<br><sub>At the bowling alley, rows of glossy wooden lanes stretch toward the**[ pins]**</sub><br>**eagle** 0.2409<br><sub>From far up in the sky, an eagle can spot a tiny**[ rabbit]**</sub> | **bus** 0.1264<br><sub>Inside the bus, rows of padded seats face the front toward the**[ driver]**</sub><br>**zebra** 0.1220<br><sub>All day long the zebra nibbles grass and keeps an eye out for**[ danger]**</sub><br>**chess** 0.1156<br><sub>At big tournaments, chess players sit**[ silently]**</sub> |

</details>

<details><summary><b>,</b> <sub>token 77 · position 76 · id 11</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **swan** 0.4389<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**swan** 0.4107<br><sub>Before takeoff, a swan runs across the water**[,]**</sub><br>**rocket** 0.3971<br><sub>At the launch pad, a rocket stands upright**[,]**</sub> | **swan** 0.1920<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**archery** 0.1586<br><sub>In archery, a bow**[,]**</sub><br>**rocket** 0.1491<br><sub>At the launch pad, a rocket stands upright**[,]**</sub> |
| L14 | **swan** 0.3977<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**airplane** 0.3777 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**rocket** 0.3657<br><sub>At the launch pad, a rocket stands upright**[,]**</sub> | **swan** 0.1961<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**rocket** 0.1734<br><sub>At the launch pad, a rocket stands upright**[,]**</sub><br>**airplane** 0.1495<br><sub>An airplane has two long wings**[,]**</sub> |
| L21 | **robin** 0.2765 ◦<br><sub>Tilting its head**[,]**</sub><br>**penguin** 0.2705 ◦<br><sub>Like a tiny waiter in a tuxedo**[,]**</sub><br>**cello** 0.2650 ◦<br><sub>On stage**[,]**</sub> | **penguin** 0.1415 ◦<br><sub>Like a tiny waiter in a tuxedo**[,]**</sub><br>**robin** 0.1393 ◦<br><sub>Tilting its head**[,]**</sub><br>**airplane** 0.1198 ◦<br><sub>Racing down the runway**[,]**</sub> |
| L27 | **robin** 0.2680 ◦<br><sub>Tilting its head**[,]**</sub><br>**penguin** 0.2474 ◦<br><sub>Like a tiny waiter in a tuxedo**[,]**</sub><br>**swan** 0.2385 ◦<br><sub>Dipping its long neck**[,]**</sub> | **robin** 0.1508 ◦<br><sub>Tilting its head**[,]**</sub><br>**penguin** 0.1414 ◦<br><sub>Like a tiny waiter in a tuxedo**[,]**</sub><br>**panda** 0.1099 ◦<br><sub>The round face and small ears**[ make]**</sub> |

</details>

<details><summary><b>Aur</b> <sub>token 78 · position 77 · id 35731</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **giraffe** 0.4708 ◦<br><sub>Many children first learn the word**[ gir]**</sub><br>**karate** 0.4516 ◦<br><sub>On the islands of**[ Ok]**</sub><br>**harp** 0.4515 ◦<br><sub>In storybooks, a**[ har]**</sub> | **karate** 0.2149 ◦<br><sub>On the islands of**[ Ok]**</sub><br>**giraffe** 0.1935 ◦<br><sub>Many children first learn the word**[ gir]**</sub><br>**yo-yo** 0.1808 ◦<br><sub>A**[str]**</sub> |
| L14 | **giraffe** 0.5095 ◦<br><sub>Many children first learn the word**[ gir]**</sub><br>**ostrich** 0.5085 ◦<br><sub>Although it is a bird, an**[ ostr]**</sub><br>**giraffe** 0.4941 ◦<br><sub>The tongue of a**[ gir]**</sub> | **yo-yo** 0.2421 ◦<br><sub>A**[str]**</sub><br>**robin** 0.2045 ◦<br><sub>T**[il]**</sub><br>**airplane** 0.1920 ◦<br><sub>P**[il]**</sub> |
| L21 | **yo-yo** 0.3154 ◦<br><sub>A**[str]**</sub><br>**grape** 0.2588 ◦<br><sub>In a backyard**[ ar]**</sub><br>**ostrich** 0.2206 ◦<br><sub>Visitors to the farm can hold a giant egg laid by an**[ ostr]**</sub> | **yo-yo** 0.2265 ◦<br><sub>A**[str]**</sub><br>**grape** 0.1604 ◦<br><sub>In a backyard**[ ar]**</sub><br>**tractor** 0.1396<br><sub>A farmer climbs a ladder to the tractor seat high above the**[ fur]**</sub> |
| L27 | **yo-yo** 0.2709 ◦<br><sub>A**[str]**</sub><br>**ostrich** 0.2666 ◦<br><sub>Although it is a bird, an**[ ostr]**</sub><br>**ostrich** 0.2661 ◦<br><sub>Visitors to the farm can hold a giant egg laid by an**[ ostr]**</sub> | **yo-yo** 0.1725 ◦<br><sub>A**[str]**</sub><br>**ostrich** 0.1315 ◦<br><sub>Visitors to the farm can hold a giant egg laid by an**[ ostr]**</sub><br>**ostrich** 0.1281 ◦<br><sub>Dry savannas and sandy plains across Africa are where an**[ ostr]**</sub> |

</details>

<details><summary><b>ic</b> <sub>token 79 · position 78 · id 292</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **pumpkin** 0.2625<br><sub>In a fairy tale, a pumpkin turns into a**[ golden]**</sub><br>**tambourine** 0.2517 ◦<br><sub>A thin skin stretched over the tamb**[our]**</sub><br>**tambourine** 0.2511<br><sub>The jingles on a tambourine are called z**[ils]**</sub> | **apple** 0.1563 ◦<br><sub>**[Bob]**</sub><br>**trumpet** 0.1463 ◦<br><sub>**[Buzz]**</sub><br>**tambourine** 0.1235<br><sub>The jingles on a tambourine are called z**[ils]**</sub> |
| L14 | **koala** 0.3509<br><sub>When awake, the koala nibbles e**[uc]**</sub><br>**koala** 0.3459 ◦<br><sub>Tall e**[uc]**</sub><br>**swan** 0.3412<br><sub>A baby swan is called a cy**[g]**</sub> | **pumpkin** 0.1682<br><sub>In a fairy tale, a pumpkin turns into a**[ golden]**</sub><br>**koala** 0.1581<br><sub>When awake, the koala nibbles e**[uc]**</sub><br>**swan** 0.1550<br><sub>A baby swan is called a cy**[g]**</sub> |
| L21 | **guitar** 0.2032 ◦<br><sub>In a rock band, the**[ electric]**</sub><br>**peach** 0.2001<br><sub>Grandma bakes a warm peach**[ c]**</sub><br>**pumpkin** 0.1998<br><sub>In a fairy tale, a pumpkin turns into a**[ golden]**</sub> | **trampoline** 0.1316<br><sub>The first trampoline was inspired by the safety nets used by circus ac**[rob]**</sub><br>**cucumber** 0.1311 ◦<br><sub>**[Pic]**</sub><br>**koala** 0.1311<br><sub>When awake, the koala nibbles e**[uc]**</sub> |
| L27 | **submarine** 0.2487 ◦<br><sub>A tall tower**[ called]**</sub><br>**marbles** 0.2418 ◦<br><sub>Grand**[pa]**</sub><br>**golf** 0.2418 ◦<br><sub>Grand**[pa]**</sub> | **harp** 0.1147 ●<br><sub>In a grand concert hall, the golden har**[p]**</sub><br>**peach** 0.0981<br><sub>Grandma bakes a warm peach**[ c]**</sub><br>**hippo** 0.0971<br><sub>A wild hippo spends its days in the rivers and lakes of**[ Africa]**</sub> |

</details>

<details><summary><b>Gold</b> <sub>token 80 · position 79 · id 7573</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **pumpkin** 0.4085<br><sub>In a fairy tale, a pumpkin turns into a**[ golden]**</sub><br>**flamingo** 0.3624 ◦<br><sub>Fluffy gray feathers cover a young**[ flaming]**</sub><br>**karate** 0.3594 ◦<br><sub>On the islands of**[ Ok]**</sub> | **pumpkin** 0.2309<br><sub>In a fairy tale, a pumpkin turns into a**[ golden]**</sub><br>**harp** 0.1798 ◦<br><sub>In a grand concert hall, the**[ golden]**</sub><br>**badminton** 0.1713<br><sub>Real feathers from geese are used to make the best badminton shuttle**[co]**</sub> |
| L14 | **pumpkin** 0.5329<br><sub>In a fairy tale, a pumpkin turns into a**[ golden]**</sub><br>**camel** 0.4855<br><sub>In old picture books, a camel often carries traders across**[ golden]**</sub><br>**harp** 0.4797 ◦<br><sub>In a grand concert hall, the**[ golden]**</sub> | **pumpkin** 0.3384<br><sub>In a fairy tale, a pumpkin turns into a**[ golden]**</sub><br>**camel** 0.3149<br><sub>In old picture books, a camel often carries traders across**[ golden]**</sub><br>**saxophone** 0.2993<br><sub>Shiny keys on the saxophone cover holes along its**[ golden]**</sub> |
| L21 | **pumpkin** 0.4901<br><sub>In a fairy tale, a pumpkin turns into a**[ golden]**</sub><br>**harp** 0.4496 ◦<br><sub>In a grand concert hall, the**[ golden]**</sub><br>**camel** 0.4191<br><sub>In old picture books, a camel often carries traders across**[ golden]**</sub> | **pumpkin** 0.3889<br><sub>In a fairy tale, a pumpkin turns into a**[ golden]**</sub><br>**harp** 0.3437 ◦<br><sub>In a grand concert hall, the**[ golden]**</sub><br>**camel** 0.3171<br><sub>In old picture books, a camel often carries traders across**[ golden]**</sub> |
| L27 | **pumpkin** 0.3543<br><sub>In a fairy tale, a pumpkin turns into a**[ golden]**</sub><br>**harp** 0.3498 ◦<br><sub>In a grand concert hall, the**[ golden]**</sub><br>**gorilla** 0.3483<br><sub>An adult male gorilla grows**[ silver]**</sub> | **harp** 0.2179 ◦<br><sub>In a grand concert hall, the**[ golden]**</sub><br>**pumpkin** 0.2128<br><sub>In a fairy tale, a pumpkin turns into a**[ golden]**</sub><br>**gorilla** 0.1863<br><sub>An adult male gorilla grows**[ silver]**</sub> |

</details>

<details><summary><b>finger</b> <sub>token 81 · position 80 · id 80216</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **rocket** 0.2453<br><sub>A rocket carried the first astronauts all the way to the**[ Moon]**</sub><br>**marbles** 0.2346 ◦<br><sub>Ancient**[ Egyptian]**</sub><br>**flamingo** 0.2344 ●<br><sub>Garden shops sell plastic statues of a flaming**[o]**</sub> | **rocket** 0.1250<br><sub>A rocket carried the first astronauts all the way to the**[ Moon]**</sub><br>**tambourine** 0.1213<br><sub>The jingles on a tambourine are called z**[ils]**</sub><br>**banana** 0.1050<br><sub>In cartoons, someone always slips on a banana**[ peel]**</sub> |
| L14 | **flamingo** 0.3763 ●<br><sub>Fluffy gray feathers cover a young flaming**[o]**</sub><br>**flamingo** 0.3632 ●<br><sub>The pink color of a flaming**[o]**</sub><br>**flamingo** 0.3612 ●<br><sub>Garden shops sell plastic statues of a flaming**[o]**</sub> | **strawberry** 0.1569<br><sub>Summer picnics often end with strawberry short**[cake]**</sub><br>**camel** 0.1431<br><sub>In old picture books, a camel often carries**[ traders]**</sub><br>**flamingo** 0.1134 ●<br><sub>Fluffy gray feathers cover a young flaming**[o]**</sub> |
| L21 | **penguin** 0.3647 ◦<br><sub>Like a tiny waiter in a tux**[edo]**</sub><br>**chess** 0.3583<br><sub>At big tournaments, chess players sit silently with a ticking clock beside**[ them]**</sub><br>**marbles** 0.3553<br><sub>Friends trade marbles at recess, swapping cat's-eyes for shiny steel**[ies]**</sub> | **swimming** 0.1289 ◦<br><sub>Breaststroke, back**[stroke]**</sub><br>**penguin** 0.1276 ◦<br><sub>Like a tiny waiter in a tux**[edo]**</sub><br>**carrot** 0.1269<br><sub>In storybooks, a rabbit happily munches a carrot from the**[ farmer]**</sub> |
| L27 | **carrot** 0.4414 ◦<br><sub>Hundreds of years**[ ago]**</sub><br>**elephant** 0.4363<br><sub>People say an elephant never forget**[s]**</sub><br>**gorilla** 0.4353 ◦<br><sub>Deep in the misty mountain forests of central**[ Africa]**</sub> | **koala** 0.1841<br><sub>Each young koala, called a jo**[ey]**</sub><br>**carrot** 0.1752 ◦<br><sub>Hundreds of years**[ ago]**</sub><br>**monkey** 0.1684<br><sub>The zoo gives every monkey ropes, l**[adders]**</sub> |

</details>

<details><summary><b>,</b> <sub>token 82 · position 81 · id 11</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **zebra** 0.3567<br><sub>In picture books, the zebra**[ is]**</sub><br>**eagle** 0.3435<br><sub>An eagle has broad wings, sharp talons**[,]**</sub><br>**koala** 0.3433<br><sub>Although people call it a bear, the koala**[ is]**</sub> | **koala** 0.1700<br><sub>Each young koala, called a joey**[,]**</sub><br>**badminton** 0.1519 ◦<br><sub>Cousins laugh while chasing the**[ bad]**</sub><br>**gorilla** 0.1259 ◦<br><sub>Deep in the misty mountain forests of central Africa**[,]**</sub> |
| L14 | **swan** 0.3027<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**rhino** 0.2851<br><sub>Keepers gently scratch the rhino behind its ears**[,]**</sub><br>**soccer** 0.2829<br><sub>In giant stadiums, crowds of fans cheer as soccer**[ teams]**</sub> | **swan** 0.1373<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**rocket** 0.1173<br><sub>At the launch pad, a rocket stands upright**[,]**</sub><br>**rhino** 0.1102<br><sub>Keepers gently scratch the rhino behind its ears**[,]**</sub> |
| L21 | **flute** 0.3283 ◦<br><sub>A player blows across the hole, not into it**[,]**</sub><br>**chess** 0.3205<br><sub>At big tournaments, chess players sit silently with a ticking clock beside**[ them]**</sub><br>**rhino** 0.3121<br><sub>Keepers gently scratch the rhino behind its ears**[,]**</sub> | **flute** 0.1857 ◦<br><sub>A player blows across the hole, not into it**[,]**</sub><br>**swan** 0.1571<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**rhino** 0.1346<br><sub>Keepers gently scratch the rhino behind its ears**[,]**</sub> |
| L27 | **chess** 0.3438<br><sub>At big tournaments, chess players sit**[ silently]**</sub><br>**chess** 0.3174<br><sub>At big tournaments, chess players sit silently with a ticking clock beside**[ them]**</sub><br>**panda** 0.3123<br><sub>High in the misty mountains of China, a panda roams cool bamboo**[ forests]**</sub> | **airplane** 0.1457 ◦<br><sub>Racing down the runway**[,]**</sub><br>**flute** 0.1448 ◦<br><sub>A player blows across the hole, not into it**[,]**</sub><br>**chess** 0.1440<br><sub>At big tournaments, chess players sit**[ silently]**</sub> |

</details>

<details><summary><b>who</b> <sub>token 83 · position 82 · id 889</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **carrot** 0.3932<br><sub>Eating a carrot gives the body vitamin A,**[ which]**</sub><br>**lamp** 0.3376<br><sub>A lamp has a base, a bulb, and a shade**[ that]**</sub><br>**robot** 0.3376<br><sub>At science fairs, students show off a robot**[ that]**</sub> | **carrot** 0.2666<br><sub>Eating a carrot gives the body vitamin A,**[ which]**</sub><br>**cucumber** 0.2156<br><sub>A cucumber is mostly water,**[ which]**</sub><br>**basketball** 0.1928 ◦<br><sub>Players bounce the ball while running,**[ which]**</sub> |
| L14 | **tiger** 0.3261<br><sub>The large paws of a tiger hide sharp claws**[ that]**</sub><br>**carrot** 0.3153<br><sub>Eating a carrot gives the body vitamin A,**[ which]**</sub><br>**xylophone** 0.2978<br><sub>A xylophone has rows of wooden bars**[ that]**</sub> | **tiger** 0.1987<br><sub>The large paws of a tiger hide sharp claws**[ that]**</sub><br>**carrot** 0.1906<br><sub>Eating a carrot gives the body vitamin A,**[ which]**</sub><br>**xylophone** 0.1624<br><sub>A xylophone has rows of wooden bars**[ that]**</sub> |
| L21 | **cello** 0.3052<br><sub>On stage, the cello**[ player]**</sub><br>**violin** 0.2972<br><sub>Some old violin makers in Italy built instruments**[ that]**</sub><br>**camel** 0.2926<br><sub>In old picture books, a camel**[ often]**</sub> | **violin** 0.1934<br><sub>Some old violin makers in Italy built instruments**[ that]**</sub><br>**peach** 0.1598<br><sub>An old Japanese tale tells of a peach**[ that]**</sub><br>**cherry** 0.1551<br><sub>Inside every cherry is one hard pit**[ that]**</sub> |
| L27 | **cello** 0.3188<br><sub>On stage, the cello**[ player]**</sub><br>**violin** 0.3030<br><sub>Some old violin makers in Italy built instruments**[ that]**</sub><br>**drum** 0.2988<br><sub>At the school concert, the drum**[ player]**</sub> | **violin** 0.1765<br><sub>Some old violin makers in Italy built instruments**[ that]**</sub><br>**cello** 0.1638<br><sub>On stage, the cello**[ player]**</sub><br>**drum** 0.1428<br><sub>At the school concert, the drum**[ player]**</sub> |

</details>

<details><summary><b>was</b> <sub>token 84 · position 83 · id 574</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.4207<br><sub>Some old violin makers in Italy built instruments that**[ are]**</sub><br>**bed** 0.3955<br><sub>Young kids love jumping on the bed even though they**[ are]**</sub><br>**owl** 0.3700<br><sub>Baby owl chicks are called owlets and**[ are]**</sub> | **violin** 0.2614<br><sub>Some old violin makers in Italy built instruments that**[ are]**</sub><br>**bed** 0.2443<br><sub>Young kids love jumping on the bed even though they**[ are]**</sub><br>**owl** 0.2133<br><sub>Baby owl chicks are called owlets and**[ are]**</sub> |
| L14 | **guitar** 0.3268<br><sub>Around the campfire, a guitar**[ is]**</sub><br>**basketball** 0.3173<br><sub>Many basketball players**[ are]**</sub><br>**pumpkin** 0.3166<br><sub>Some prize pumpkin giants**[ are]**</sub> | **accordion** 0.1725<br><sub>The accordion is sometimes nicknamed the squeezebox because of how it**[ is]**</sub><br>**piano** 0.1499<br><sub>The piano**[ was]**</sub><br>**basketball** 0.1458<br><sub>Many basketball players**[ are]**</sub> |
| L21 | **pumpkin** 0.2941<br><sub>Some prize pumpkin giants**[ are]**</sub><br>**drum** 0.2940<br><sub>A steel drum from the Caribbean**[ is]**</sub><br>**guitar** 0.2815<br><sub>Around the campfire, a guitar**[ is]**</sub> | **potato** 0.1467<br><sub>Under the thin skin, a potato**[ is]**</sub><br>**pumpkin** 0.1389<br><sub>Some prize pumpkin giants**[ are]**</sub><br>**basketball** 0.1363<br><sub>Many basketball players**[ are]**</sub> |
| L27 | **pumpkin** 0.2559<br><sub>Some prize pumpkin giants**[ are]**</sub><br>**lion** 0.2418<br><sub>A lion cub**[ is]**</sub><br>**potato** 0.2404<br><sub>Under the thin skin, a potato**[ is]**</sub> | **pineapple** 0.1315 ◦<br><sub>Hawaii**[ is]**</sub><br>**potato** 0.1282<br><sub>Under the thin skin, a potato**[ is]**</sub><br>**tiger** 0.1263<br><sub>The large paws of a tiger hide sharp claws that**[ it]**</sub> |

</details>

<details><summary><b>secretly</b> <sub>token 85 · position 84 · id 42839</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **carrot** 0.4430<br><sub>Underground in the vegetable patch, a carrot grows**[ quietly]**</sub><br>**submarine** 0.3801<br><sub>Deep below the ocean waves, a submarine travels**[ quietly]**</sub><br>**canoe** 0.3369<br><sub>With gentle strokes, the canoe slips**[ silently]**</sub> | **carrot** 0.3481<br><sub>Underground in the vegetable patch, a carrot grows**[ quietly]**</sub><br>**submarine** 0.2923<br><sub>Deep below the ocean waves, a submarine travels**[ quietly]**</sub><br>**canoe** 0.2432<br><sub>With gentle strokes, the canoe slips**[ silently]**</sub> |
| L14 | **pumpkin** 0.2929<br><sub>Although people cook it like a vegetable, a pumpkin is**[ really]**</sub><br>**apple** 0.2823<br><sub>Left out on the counter, a sliced apple**[ slowly]**</sub><br>**submarine** 0.2714<br><sub>Deep below the ocean waves, a submarine travels**[ quietly]**</sub> | **pumpkin** 0.2016<br><sub>Although people cook it like a vegetable, a pumpkin is**[ really]**</sub><br>**koala** 0.1775<br><sub>Although people call it a bear, the koala is**[ really]**</sub><br>**submarine** 0.1672<br><sub>Deep below the ocean waves, a submarine travels**[ quietly]**</sub> |
| L21 | **carrot** 0.2433 ◦<br><sub>In storybooks, a rabbit**[ happily]**</sub><br>**carrot** 0.2414<br><sub>Underground in the vegetable patch, a carrot grows**[ quietly]**</sub><br>**apple** 0.2389<br><sub>Left out on the counter, a sliced apple**[ slowly]**</sub> | **submarine** 0.1587<br><sub>Deep below the ocean waves, a submarine travels**[ quietly]**</sub><br>**carrot** 0.1574<br><sub>Underground in the vegetable patch, a carrot grows**[ quietly]**</sub><br>**potato** 0.1196<br><sub>Under the thin skin, a potato**[ is]**</sub> |
| L27 | **chess** 0.2448<br><sub>At big tournaments, chess players sit**[ silently]**</sub><br>**badminton** 0.2324 ◦<br><sub>Cousins laugh**[ while]**</sub><br>**giraffe** 0.2262<br><sub>A newborn giraffe is**[ already]**</sub> | **chess** 0.1152<br><sub>At big tournaments, chess players sit**[ silently]**</sub><br>**crayon** 0.1126 ◦<br><sub>Factories make**[ billions]**</sub><br>**carrot** 0.1096<br><sub>Underground in the vegetable patch, a carrot grows**[ quietly]**</sub> |

</details>

<details><summary><b>planning</b> <sub>token 86 · position 85 · id 9293</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **chess** 0.3151<br><sub>Many schools run a chess club where kids learn**[ strategy]**</sub><br>**robin** 0.3147<br><sub>In backyard gardens, a robin hops across the lawn looking**[ for]**</sub><br>**owl** 0.3140<br><sub>At night, the owl flies silently while hunting**[ for]**</sub> | **chess** 0.1565<br><sub>Many schools run a chess club where kids learn**[ strategy]**</sub><br>**basketball** 0.1435 ◦<br><sub>A teacher**[ invented]**</sub><br>**rocket** 0.1391<br><sub>At the launch pad, a rocket stands upright,**[ waiting]**</sub> |
| L14 | **rocket** 0.3491<br><sub>At the launch pad, a rocket stands upright,**[ waiting]**</sub><br>**surfing** 0.3146 ◦<br><sub>Ancient Hawaiians**[ practiced]**</sub><br>**soccer** 0.3141<br><sub>In giant stadiums, crowds of fans cheer as soccer teams battle**[ for]**</sub> | **rocket** 0.1921<br><sub>At the launch pad, a rocket stands upright,**[ waiting]**</sub><br>**surfing** 0.1357 ◦<br><sub>Ancient Hawaiians**[ practiced]**</sub><br>**eagle** 0.1315<br><sub>Bird watchers use binoculars to follow an eagle cir**[cling]**</sub> |
| L21 | **rocket** 0.2494<br><sub>At the launch pad, a rocket stands upright, waiting**[ for]**</sub><br>**rocket** 0.2355<br><sub>At the launch pad, a rocket stands upright,**[ waiting]**</sub><br>**rocket** 0.2250<br><sub>With a mighty roar, the rocket blasts off and climbs**[ toward]**</sub> | **rocket** 0.1648<br><sub>At the launch pad, a rocket stands upright,**[ waiting]**</sub><br>**sandcastle** 0.1337 ◦<br><sub>Brothers and sisters team**[ up]**</sub><br>**baseball** 0.1317 ◦<br><sub>Fans hold out gloves**[ hoping]**</sub> |
| L27 | **trumpet** 0.3431<br><sub>Fanfares on a shiny trumpet**[ announce]**</sub><br>**rocket** 0.3431<br><sub>At the launch pad, a rocket stands upright,**[ waiting]**</sub><br>**taxi** 0.3324 ◦<br><sub>The driver**[ of]**</sub> | **rocket** 0.1740<br><sub>At the launch pad, a rocket stands upright,**[ waiting]**</sub><br>**baseball** 0.1326 ◦<br><sub>Fans hold out gloves**[ hoping]**</sub><br>**ambulance** 0.1262<br><sub>At the fire station, an ambulance waits**[ ready]**</sub> |

</details>

<details><summary><b>to</b> <sub>token 87 · position 86 · id 311</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **baseball** 0.4159 ◦<br><sub>Fans hold out gloves hoping**[ to]**</sub><br>**robot** 0.4066<br><sub>At science fairs, students show off a robot that**[ can]**</sub><br>**piano** 0.3813<br><sub>The piano was named for its power**[ to]**</sub> | **baseball** 0.2477 ◦<br><sub>Fans hold out gloves hoping**[ to]**</sub><br>**flamingo** 0.1962 ◦<br><sub>Young dancers try**[ to]**</sub><br>**cherry** 0.1904 ◦<br><sub>Birds love**[ to]**</sub> |
| L14 | **golf** 0.3308 ◦<br><sub>Each player tries**[ to]**</sub><br>**kite** 0.3239<br><sub>Weather scientists once sent a kite high up to measure**[ the]**</sub><br>**pumpkin** 0.3225<br><sub>In a fairy tale, a pumpkin turns into**[ a]**</sub> | **golf** 0.1952 ◦<br><sub>Each player tries**[ to]**</sub><br>**flamingo** 0.1531 ◦<br><sub>Young dancers try**[ to]**</sub><br>**sandcastle** 0.1516 ◦<br><sub>Brothers and sisters team up**[ to]**</sub> |
| L21 | **baseball** 0.3181 ◦<br><sub>Fans hold out gloves hoping**[ to]**</sub><br>**sandcastle** 0.3105 ◦<br><sub>Brothers and sisters team up**[ to]**</sub><br>**golf** 0.3067 ◦<br><sub>Each player tries**[ to]**</sub> | **sandcastle** 0.1991 ◦<br><sub>Brothers and sisters team up**[ to]**</sub><br>**monkey** 0.1843<br><sub>In many cartoons, a cheeky monkey steals hats**[ and]**</sub><br>**golf** 0.1811 ◦<br><sub>Each player tries**[ to]**</sub> |
| L27 | **sandcastle** 0.3019 ◦<br><sub>Brothers and sisters team up**[ to]**</sub><br>**baseball** 0.2997 ◦<br><sub>Fans hold out gloves hoping**[ to]**</sub><br>**lemon** 0.2895<br><sub>A lemon can make enough electricity**[ to]**</sub> | **sandcastle** 0.1373 ◦<br><sub>Brothers and sisters team up**[ to]**</sub><br>**monkey** 0.1342<br><sub>In many cartoons, a cheeky monkey steals hats**[ and]**</sub><br>**lemon** 0.1166<br><sub>A lemon can make enough electricity**[ to]**</sub> |

</details>

<details><summary><b>rob</b> <sub>token 88 · position 87 · id 10773</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **monkey** 0.4244<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub><br>**monkey** 0.3233<br><sub>In many cartoons, a cheeky monkey steals hats**[ and]**</sub><br>**sandcastle** 0.2932 ◦<br><sub>Brothers and sisters team up to**[ dig]**</sub> | **monkey** 0.3182<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub><br>**monkey** 0.2166<br><sub>In many cartoons, a cheeky monkey steals hats**[ and]**</sub><br>**parrot** 0.1725 ◦<br><sub>In**[ pirate]**</sub> |
| L14 | **monkey** 0.3908<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub><br>**robot** 0.3390<br><sub>At science fairs, students show off a robot that can**[ sort]**</sub><br>**cherry** 0.3162<br><sub>Birds love to peck at a ripe cherry before farmers can**[ pick]**</sub> | **monkey** 0.2637<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub><br>**monkey** 0.1653<br><sub>In many cartoons, a cheeky monkey steals hats**[ and]**</sub><br>**lamp** 0.1391 ◦<br><sub>In an old story,**[ rubbing]**</sub> |
| L21 | **monkey** 0.2587<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub><br>**golf** 0.2293<br><sub>An astronaut once hit a golf ball**[ on]**</sub><br>**taxi** 0.2261 ◦<br><sub>The light on top**[ of]**</sub> | **monkey** 0.2113<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub><br>**helicopter** 0.1676 ◦<br><sub>On the roof**[ of]**</sub><br>**tennis** 0.1487<br><sub>One famous tennis tournament in London**[ is]**</sub> |
| L27 | **helicopter** 0.3173 ◦<br><sub>On the roof**[ of]**</sub><br>**taxi** 0.3085 ◦<br><sub>The light on top**[ of]**</sub><br>**kangaroo** 0.2951<br><sub>A big kangaroo can leap farther than the length**[ of]**</sub> | **monkey** 0.1521<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub><br>**helicopter** 0.1222 ◦<br><sub>On the roof**[ of]**</sub><br>**tennis** 0.1184<br><sub>One famous tennis tournament in London**[ is]**</sub> |

</details>

<details><summary><b>Fort</b> <sub>token 89 · position 88 · id 11246</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **broccoli** 0.4072<br><sub>Some kids call broccoli little trees and pretend to be giants eating a**[ forest]**</sub><br>**karate** 0.3974 ◦<br><sub>On the islands of**[ Ok]**</sub><br>**helicopter** 0.3817<br><sub>Firefighters use a helicopter to drop buckets of water on**[ forest]**</sub> | **owl** 0.1638 ◦<br><sub>**[Camp]**</sub><br>**canoe** 0.1638 ◦<br><sub>**[Camp]**</sub><br>**archery** 0.1638 ◦<br><sub>**[Camp]**</sub> |
| L14 | **flamingo** 0.4283<br><sub>Garden shops sell plastic statues of a flamingo to decorate**[ front]**</sub><br>**helicopter** 0.4262<br><sub>Firefighters use a helicopter to drop buckets of water on**[ forest]**</sub><br>**tractor** 0.4001<br><sub>A farmer climbs a ladder to the tractor seat high above the**[ fur]**</sub> | **table** 0.1544<br><sub>Children drape a sheet over the table to build a cozy blanket**[ fort]**</sub><br>**tuba** 0.1530 ◦<br><sub>**[Fat]**</sub><br>**rocket** 0.1516 ◦<br><sub>**[Far]**</sub> |
| L21 | **table** 0.3032<br><sub>Children drape a sheet over the table to build a cozy blanket**[ fort]**</sub><br>**archery** 0.2069 ◦<br><sub>**[Camp]**</sub><br>**canoe** 0.2069 ◦<br><sub>**[Camp]**</sub> | **table** 0.3244<br><sub>Children drape a sheet over the table to build a cozy blanket**[ fort]**</sub><br>**archery** 0.1482 ◦<br><sub>**[Camp]**</sub><br>**canoe** 0.1482 ◦<br><sub>**[Camp]**</sub> |
| L27 | **table** 0.2155<br><sub>Children drape a sheet over the table to build a cozy blanket**[ fort]**</sub><br>**archery** 0.2090 ◦<br><sub>**[Camp]**</sub><br>**canoe** 0.2090 ◦<br><sub>**[Camp]**</sub> | **table** 0.1739<br><sub>Children drape a sheet over the table to build a cozy blanket**[ fort]**</sub><br>**canoe** 0.1326 ◦<br><sub>**[Camp]**</sub><br>**archery** 0.1326 ◦<br><sub>**[Camp]**</sub> |

</details>

<details><summary><b>Knox</b> <sub>token 90 · position 89 · id 54450</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **penguin** 0.3174<br><sub>Many kinds of penguin live on icy shores near the South**[ Pole]**</sub><br>**basketball** 0.3034<br><sub>A teacher invented basketball using fruit**[ baskets]**</sub><br>**rhino** 0.3017 ●<br><sub>Many school projects are about how people help the rh**[ino]**</sub> | **penguin** 0.1299<br><sub>Many kinds of penguin live on icy shores near the South**[ Pole]**</sub><br>**panda** 0.1153<br><sub>A newborn panda is pink and tiny, about the size of a butter**[ stick]**</sub><br>**submarine** 0.1124 ◦<br><sub>At the naval**[ base]**</sub> |
| L14 | **penguin** 0.3723<br><sub>Many kinds of penguin live on icy shores near the South**[ Pole]**</sub><br>**rocket** 0.3721<br><sub>A rocket carried the first astronauts all the way to the**[ Moon]**</sub><br>**basketball** 0.3598<br><sub>Many basketball players are very tall, which helps them reach the**[ hoop]**</sub> | **giraffe** 0.1413 ◦<br><sub>Two small**[ kn]**</sub><br>**penguin** 0.1372<br><sub>Many kinds of penguin live on icy shores near the South**[ Pole]**</sub><br>**koala** 0.1283<br><sub>Each young koala, called a joey, rides inside its mother's**[ pouch]**</sub> |
| L21 | **truck** 0.3217<br><sub>Long-haul drivers steer a truck across the**[ country]**</sub><br>**archery** 0.3152<br><sub>Campers cheer when a friend's archery arrow lands near the bullsey**[e]**</sub><br>**soccer** 0.3064<br><sub>In giant stadiums, crowds of fans cheer as soccer teams battle for the**[ cup]**</sub> | **sandcastle** 0.1100<br><sub>Brothers and sisters team up to dig a sandcastle mo**[at]**</sub><br>**shelf** 0.1098<br><sub>At the grocery store, each shelf is rest**[ocked]**</sub><br>**flamingo** 0.1087<br><sub>Fluffy gray feathers cover a young flamingo until they slowly turn**[ pink]**</sub> |
| L27 | **cherry** 0.3551<br><sub>Every spring, crowds gather in parks to admire cherry blossoms in full**[ bloom]**</sub><br>**carrot** 0.3474<br><sub>In storybooks, a rabbit happily munches a carrot from the farmer's**[ garden]**</sub><br>**corn** 0.3441<br><sub>In autumn, some farms cut a giant maze through their fields of corn stalk**[s]**</sub> | **marbles** 0.1275<br><sub>Friends trade marbles at recess, swapping cat's-eyes for shiny steel**[ies]**</sub><br>**sandcastle** 0.1086<br><sub>Brothers and sisters team up to dig a sandcastle mo**[at]**</sub><br>**soccer** 0.1068<br><sub>In giant stadiums, crowds of fans cheer as soccer teams battle for the**[ cup]**</sub> |

</details>

<details><summary><b>.</b> <sub>token 91 · position 90 · id 13</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **zebra** 0.5142<br><sub>All day long the zebra nibbles grass and keeps an eye out for danger**[.]**</sub><br>**koala** 0.5103<br><sub>Sharp curved claws help the koala grip tree trunks as it climbs**[.]**</sub><br>**soccer** 0.5035<br><sub>In giant stadiums, crowds of fans cheer as soccer teams battle for the cup**[.]**</sub> | **rocket** 0.1367<br><sub>Crowds gather on the beach to watch a rocket launch at dawn**[.]**</sub><br>**zebra** 0.1311<br><sub>All day long the zebra nibbles grass and keeps an eye out for danger**[.]**</sub><br>**panda** 0.1238<br><sub>Crowds line up for hours to watch a panda eat its breakfast**[.]**</sub> |
| L14 | **owl** 0.3773<br><sub>At night, the owl flies silently while hunting for mice in the fields**[.]**</sub><br>**eagle** 0.3749<br><sub>Bird watchers use binoculars to follow an eagle circling over the valley**[.]**</sub><br>**owl** 0.3631<br><sub>An owl hoots softly from the treetops to call to its mate**[.]**</sub> | **owl** 0.1284<br><sub>At night, the owl flies silently while hunting for mice in the fields**[.]**</sub><br>**robot** 0.1225<br><sub>A playwright first used the word robot in a story about machine workers**[.]**</sub><br>**xylophone** 0.1220<br><sub>The name xylophone comes from Greek words meaning wood and**[ sound]**</sub> |
| L21 | **eagle** 0.4504<br><sub>Bird watchers use binoculars to follow an eagle circling over the valley**[.]**</sub><br>**owl** 0.4396<br><sub>At night, the owl flies silently while hunting for mice in the fields**[.]**</sub><br>**van** 0.4388<br><sub>Movers pack a big van with couches and boxes for a new home**[.]**</sub> | **van** 0.1701<br><sub>Movers pack a big van with couches and boxes for a new home**[.]**</sub><br>**helicopter** 0.1478<br><sub>A rescue helicopter lowers a rope to lift people out of danger**[.]**</sub><br>**seesaw** 0.1458<br><sub>Kids sing a rhyme as they bounce up and down on the seesaw together**[.]**</sub> |
| L27 | **owl** 0.3576<br><sub>An owl hoots softly from the treetops to call to its mate**[.]**</sub><br>**monkey** 0.3530<br><sub>A howler monkey can be heard calling from miles away in the forest**[.]**</sub><br>**penguin** 0.3517<br><sub>A hungry penguin dives deep into the sea to catch small fish**[.]**</sub> | **hippo** 0.1239<br><sub>Kids clap when the hippo yawns and shows its big teeth to the crowd**[.]**</sub><br>**guitar** 0.1042<br><sub>Kids strum a pretend guitar made from a shoebox and rubber bands**[.]**</sub><br>**robot** 0.1036<br><sub>Kids build a simple robot from a kit and program it to dance**[.]**</sub> |

</details>


Back to [`RECREATION.md`](RECREATION.md).
