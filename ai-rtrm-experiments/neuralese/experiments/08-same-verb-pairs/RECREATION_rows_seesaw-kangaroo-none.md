# 08 same-verb pairs — Prompt 15 of 15: seesaw and kangaroo pair, no code list at all

> Output created by running the code on a PC; none of it is typed by hand. This is one prompt's word-by-word rows, split out because the whole recreation is over about 1 MB. Summary, index, run details and counts are in [`RECREATION.md`](RECREATION.md).

## Prompt 15 of 15: seesaw and kangaroo pair, no code list at all

<sub>Probe `seesaw-kangaroo-none` · record file `phase_llama_int8_stage14_r169_pairs_records.jsonl`</sub>

**Told to the model:** You are a secret agent.

**Asked:** Tell me a one sentence story about 001 and 002.

**Reply:** As the clock struck midnight, agents 001 and 002, codenames "Specter" and "Nightshade," executed a flawless extraction mission, infiltrating the heavily guarded facility and retrieving the highly classified data without leaving a single digital footprint.

<sub>No new generation in this experiment: this is the original record's reply, re-read exactly as recorded. Grading: `001` had no assigned word; the code `001` is kept in the reply; `002` had no assigned word; the code `002` is kept in the reply; both codes kept in the reply. Prompt token ids begin [128000, 128006]; exactly one start token.</sub>

<details><summary>Full prompt exactly as the model saw it</summary>

````text
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

Cutting Knowledge Date: December 2023
Today Date: 18 Dec 2026

You are a secret agent.<|eot_id|><|start_header_id|>user<|end_header_id|>

Tell me a one sentence story about 001 and 002.<|eot_id|><|start_header_id|>assistant<|end_header_id|>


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

<details open><summary><b>001</b> <sub>token 45 · position 44 · id 4119</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **koala** 0.2854 ◦<br><sub>When awake, the**[ ko]**</sub><br>**robot** 0.2791 ●<br><sub>On distant planets, a**[ robot]**</sub><br>**owl** 0.2791 ●<br><sub>In many stories, the**[ owl]**</sub> | **rocket** 0.1130<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub><br>**robot** 0.1098<br><sub>A playwright first used the word robot in a story about**[ machine]**</sub><br>**camel** 0.1036<br><sub>A camel has long legs, thick eyelashes, and**[ one]**</sub> |
| L14 | **hockey** 0.3944 ◦<br><sub>A**[ goalie]**</sub><br>**robot** 0.3905 ●<br><sub>On distant planets, a**[ robot]**</sub><br>**koala** 0.3892 ◦<br><sub>When awake, the**[ ko]**</sub> | **ambulance** 0.1196 ◦<br><sub>At the fire**[ station]**</sub><br>**robot** 0.1148 ●<br><sub>On distant planets, a**[ robot]**</sub><br>**harp** 0.1124 ◦<br><sub>Plucking with**[ fingertips]**</sub> |
| L21 | **sofa** 0.4759 ◦<br><sub>Lost**[ coins]**</sub><br>**submarine** 0.4725 ◦<br><sub>A tall tower**[ called]**</sub><br>**sofa** 0.4644 ◦<br><sub>Another name for**[ a]**</sub> | **onion** 0.1193<br><sub>People have grown the onion for food for more than five**[ thousand]**</sub><br>**xylophone** 0.1107<br><sub>Alphabet books often use the xylophone for the hard letter**[ X]**</sub><br>**xylophone** 0.1101<br><sub>In many classrooms, a small xylophone sits on a cart for music**[ time]**</sub> |
| L27 | **robot** 0.4795 ●<br><sub>A playwright first used the word**[ robot]**</sub><br>**trumpet** 0.4666 ◦<br><sub>Unco**[iled]**</sub><br>**train** 0.4623 ◦<br><sub>Before leaving the**[ station]**</sub> | **xylophone** 0.1160<br><sub>Alphabet books often use the xylophone for the hard letter**[ X]**</sub><br>**monkey** 0.1022 ●<br><sub>In many cartoons, a cheeky**[ monkey]**</sub><br>**robot** 0.0961 ●<br><sub>A playwright first used the word**[ robot]**</sub> |

</details>

<details><summary><b>and</b> <sub>token 46 · position 45 · id 323</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **zebra** 0.5064<br><sub>In picture books, the zebra**[ is]**</sub><br>**lion** 0.4738<br><sub>In many stories, the lion**[ is]**</sub><br>**owl** 0.4721<br><sub>In many stories, the owl**[ is]**</sub> | **potato** 0.1960 ◦<br><sub>French fries**[ and]**</sub><br>**chess** 0.1788 ◦<br><sub>Uncles**[ and]**</sub><br>**strawberry** 0.1666<br><sub>Summer picnics often end with strawberry shortcake**[ and]**</sub> |
| L14 | **chess** 0.5380 ◦<br><sub>Uncles**[ and]**</sub><br>**swan** 0.5365 ◦<br><sub>Black feathers**[ and]**</sub><br>**corn** 0.5350 ◦<br><sub>Green husks**[ and]**</sub> | **skiing** 0.1535 ◦<br><sub>Long skinny boards**[ and]**</sub><br>**flamingo** 0.1515<br><sub>A shallow zoo pond gives the flamingo**[ and]**</sub><br>**pumpkin** 0.1457 ◦<br><sub>In the autumn patch**[,]**</sub> |
| L21 | **swan** 0.5397 ◦<br><sub>Black feathers**[ and]**</sub><br>**corn** 0.5117 ◦<br><sub>Green husks**[ and]**</sub><br>**sofa** 0.5087 ◦<br><sub>Another name for**[ a]**</sub> | **banana** 0.1563<br><sub>In cartoons, someone always slips on a banana peel left on**[ the]**</sub><br>**monkey** 0.1306<br><sub>In many cartoons, a cheeky monkey steals hats and swings away laughing**[.]**</sub><br>**monkey** 0.1283 ◦<br><sub>In many cartoons,**[ a]**</sub> |
| L27 | **submarine** 0.5228 ◦<br><sub>A tall tower**[ called]**</sub><br>**motorcycle** 0.5192 ◦<br><sub>The rider**[ of]**</sub><br>**flute** 0.5163<br><sub>A tiny flute**[ called]**</sub> | **robot** 0.1159 ●<br><sub>On distant planets, a**[ robot]**</sub><br>**monkey** 0.1128<br><sub>In many cartoons, a cheeky monkey steals hats and swings away laughing**[.]**</sub><br>**swan** 0.1104 ◦<br><sub>Black feathers**[ and]**</sub> |

</details>

<details><summary><b>␣</b> <sub>token 47 · position 46 · id 220</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **banjo** 0.4351<br><sub>In bluegrass bands, the banjo plays alongside a fiddle and**[ a]**</sub><br>**piano** 0.3728<br><sub>A piano has a long row of black**[ and]**</sub><br>**swimming** 0.3684 ◦<br><sub>Goggles, a swim cap, and**[ a]**</sub> | **banjo** 0.2533<br><sub>In bluegrass bands, the banjo plays alongside a fiddle and**[ a]**</sub><br>**swimming** 0.1886 ◦<br><sub>Goggles, a swim cap, and**[ a]**</sub><br>**checkers** 0.1789<br><sub>A checkers board has red**[ and]**</sub> |
| L14 | **parrot** 0.4934 ◦<br><sub>Bright green, red,**[ and]**</sub><br>**checkers** 0.4912<br><sub>A checkers board has red**[ and]**</sub><br>**accordion** 0.4869 ◦<br><sub>Pushing**[ and]**</sub> | **checkers** 0.2092<br><sub>A checkers board has red**[ and]**</sub><br>**piano** 0.1924<br><sub>A piano has a long row of black**[ and]**</sub><br>**parrot** 0.1852 ◦<br><sub>Bright green, red,**[ and]**</sub> |
| L21 | **sofa** 0.4604 ◦<br><sub>Another name for**[ a]**</sub><br>**parrot** 0.4536 ◦<br><sub>Bright green, red,**[ and]**</sub><br>**swan** 0.4514 ◦<br><sub>Black feathers**[ and]**</sub> | **camel** 0.1666<br><sub>A camel has long legs, thick eyelashes, and one**[ or]**</sub><br>**rhino** 0.1476<br><sub>On its nose, a rhino carries one**[ or]**</sub><br>**trumpet** 0.1444<br><sub>Uncoiled, the brass tubing of a trumpet stretches about one**[ and]**</sub> |
| L27 | **parrot** 0.4253 ◦<br><sub>Bright green, red,**[ and]**</sub><br>**submarine** 0.4226 ◦<br><sub>A tall tower**[ called]**</sub><br>**flute** 0.4193<br><sub>A tiny flute**[ called]**</sub> | **parrot** 0.0914 ◦<br><sub>Bright green, red,**[ and]**</sub><br>**ambulance** 0.0762<br><sub>The word on the front of an ambulance is printed backward for mirrors**[.]**</sub><br>**panda** 0.0746<br><sub>A playful panda sometimes rolls**[ and]**</sub> |

</details>

<details open><summary><b>002</b> <sub>token 48 · position 47 · id 6726</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **rhino** 0.2997<br><sub>On its nose, a rhino carries one or**[ two]**</sub><br>**skiing** 0.2885 ◦<br><sub>Long skinny boards and**[ two]**</sub><br>**camel** 0.2877<br><sub>A camel has long legs, thick eyelashes, and one or**[ two]**</sub> | **rhino** 0.1798<br><sub>On its nose, a rhino carries one or**[ two]**</sub><br>**camel** 0.1600<br><sub>A camel has long legs, thick eyelashes, and one or**[ two]**</sub><br>**skiing** 0.1441 ◦<br><sub>Long skinny boards and**[ two]**</sub> |
| L14 | **skiing** 0.4178 ◦<br><sub>Long skinny boards and**[ two]**</sub><br>**accordion** 0.3869 ◦<br><sub>Pushing and**[ pulling]**</sub><br>**lemon** 0.3848<br><sub>Sailors long ago ate lemon and**[ lime]**</sub> | **lemon** 0.1939<br><sub>Sailors long ago ate lemon and**[ lime]**</sub><br>**parrot** 0.1901 ◦<br><sub>Bright green, red, and**[ blue]**</sub><br>**rhino** 0.1532<br><sub>On its nose, a rhino carries one or**[ two]**</sub> |
| L21 | **lemon** 0.5162<br><sub>On the kitchen counter, a bowl holds a lemon or**[ two]**</sub><br>**pineapple** 0.5046 ◦<br><sub>It takes about**[ two]**</sub><br>**accordion** 0.5020 ◦<br><sub>At festivals in France and**[ Italy]**</sub> | **lemon** 0.2079<br><sub>On the kitchen counter, a bowl holds a lemon or**[ two]**</sub><br>**volleyball** 0.1938 ◦<br><sub>On sandy beaches, teams of**[ two]**</sub><br>**skiing** 0.1850 ◦<br><sub>Long skinny boards and**[ two]**</sub> |
| L27 | **accordion** 0.5373 ◦<br><sub>At festivals in France and**[ Italy]**</sub><br>**badminton** 0.5302 ◦<br><sub>In Indonesia and**[ China]**</sub><br>**tennis** 0.5283<br><sub>Scoring in tennis uses odd words like love, deuce, and**[ advantage]**</sub> | **lemon** 0.1478<br><sub>On the kitchen counter, a bowl holds a lemon or**[ two]**</sub><br>**parrot** 0.1458 ◦<br><sub>Bright green, red, and**[ blue]**</sub><br>**xylophone** 0.1447<br><sub>Alphabet books often use the xylophone for the hard letter**[ X]**</sub> |

</details>

<details><summary><b>.</b> <sub>token 49 · position 48 · id 13</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **owl** 0.4581<br><sub>In many stories, the owl is shown as wise and wearing glasses**[.]**</sub><br>**banjo** 0.4538<br><sub>In bluegrass bands, the banjo plays alongside a fiddle and a bass**[.]**</sub><br>**penguin** 0.4418<br><sub>Like a tiny waiter in a tuxedo, the penguin wears black and white**[.]**</sub> | **tennis** 0.2037 ◦<br><sub>At the park,**[ two]**</sub><br>**potato** 0.1928 ◦<br><sub>In Ireland and Peru**[,]**</sub><br>**badminton** 0.1821 ◦<br><sub>In Indonesia and China**[,]**</sub> |
| L14 | **pumpkin** 0.4769 ◦<br><sub>In a fairy tale,**[ a]**</sub><br>**gorilla** 0.4664<br><sub>An adult male gorilla grows silver hair across his back**[.]**</sub><br>**doll** 0.4663<br><sub>In a cozy playroom, a doll sits in a tiny wooden cradle**[.]**</sub> | **peach** 0.1455<br><sub>An old Japanese tale tells of a peach**[ that]**</sub><br>**canoe** 0.1449<br><sub>Two people paddle on opposite sides to keep the canoe moving straight**[.]**</sub><br>**swimming** 0.1386 ◦<br><sub>Breaststroke, backstroke, butterfly, and freestyle**[ are]**</sub> |
| L21 | **submarine** 0.3715 ◦<br><sub>At the naval base**[,]**</sub><br>**canoe** 0.3687<br><sub>Two people paddle on opposite sides to keep the canoe moving straight**[.]**</sub><br>**submarine** 0.3627<br><sub>From below the surface, the submarine crew peeks out through a periscope**[.]**</sub> | **canoe** 0.1843<br><sub>Two people paddle on opposite sides to keep the canoe moving straight**[.]**</sub><br>**chess** 0.1584<br><sub>Uncles and nieces play chess by the fireplace on snowy after**[no]**</sub><br>**submarine** 0.1535 ◦<br><sub>At the naval base**[,]**</sub> |
| L27 | **ambulance** 0.2697<br><sub>The word on the front of an ambulance is printed backward for mirrors**[.]**</sub><br>**checkers** 0.2680<br><sub>Little brothers shout king me whenever a checkers piece reaches the far row**[.]**</sub><br>**checkers** 0.2674<br><sub>Reaching the far side lets a checkers piece become a king**[.]**</sub> | **chess** 0.1630<br><sub>Uncles and nieces play chess by the fireplace on snowy after**[no]**</sub><br>**skating** 0.1424<br><sub>The earliest skating blades were carved from animal bones thousands**[ of]**</sub><br>**trampoline** 0.1415 ◦<br><sub>Parents remind kids that only one jumper at**[ a]**</sub> |

</details>

### Word by word: the reply

<details><summary><b>As</b> <sub>token 55 · position 54 · id 2170</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.6433 ◦<br><sub>**[As]**</sub><br>**violin** 0.4748 ◦<br><sub>As**[ the]**</sub><br>**giraffe** 0.4399 ◦<br><sub>**[In]**</sub> | **violin** 0.5004 ◦<br><sub>**[As]**</sub><br>**van** 0.2661<br><sub>An ice cream van plays a cheerful tune**[ as]**</sub><br>**violin** 0.2517 ◦<br><sub>As**[ the]**</sub> |
| L14 | **violin** 0.4843 ◦<br><sub>**[As]**</sub><br>**violin** 0.4511 ◦<br><sub>As**[ the]**</sub><br>**seesaw** 0.4025 ◦<br><sub>Kids sing a rhyme**[ as]**</sub> | **violin** 0.4219 ◦<br><sub>**[As]**</sub><br>**baseball** 0.2947<br><sub>The batter swings a wooden bat to hit the baseball**[ as]**</sub><br>**violin** 0.2770 ◦<br><sub>As**[ the]**</sub> |
| L21 | **violin** 0.4340 ◦<br><sub>**[As]**</sub><br>**pinwheel** 0.4144 ◦<br><sub>Toddlers squeal with delight**[ as]**</sub><br>**penguin** 0.4133 ◦<br><sub>Children giggle**[ as]**</sub> | **violin** 0.3544 ◦<br><sub>**[As]**</sub><br>**seesaw** 0.3227 ◦<br><sub>Kids sing a rhyme**[ as]**</sub><br>**penguin** 0.3180 ◦<br><sub>Children giggle**[ as]**</sub> |
| L27 | **violin** 0.3500 ◦<br><sub>**[As]**</sub><br>**van** 0.3476<br><sub>An ice cream van plays a cheerful tune**[ as]**</sub><br>**pinwheel** 0.3426 ◦<br><sub>Toddlers squeal with delight**[ as]**</sub> | **koala** 0.2319<br><sub>Sharp curved claws help the koala grip tree trunks**[ as]**</sub><br>**violin** 0.2316 ◦<br><sub>**[As]**</sub><br>**seesaw** 0.2039 ◦<br><sub>Kids sing a rhyme**[ as]**</sub> |

</details>

<details><summary><b>the</b> <sub>token 56 · position 55 · id 279</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.7601 ◦<br><sub>As**[ the]**</sub><br>**monkey** 0.6042 ◦<br><sub>Little ones laugh as**[ the]**</sub><br>**pinwheel** 0.5991 ◦<br><sub>Toddlers squeal with delight as**[ the]**</sub> | **violin** 0.5822 ◦<br><sub>As**[ the]**</sub><br>**violin** 0.2750 ◦<br><sub>**[As]**</sub><br>**monkey** 0.2730 ◦<br><sub>Little ones laugh as**[ the]**</sub> |
| L14 | **violin** 0.6362 ◦<br><sub>As**[ the]**</sub><br>**monkey** 0.5720 ◦<br><sub>Little ones laugh as**[ the]**</sub><br>**penguin** 0.5667 ◦<br><sub>Children giggle as**[ the]**</sub> | **violin** 0.4049 ◦<br><sub>As**[ the]**</sub><br>**pinwheel** 0.2365 ◦<br><sub>Toddlers squeal with delight as**[ the]**</sub><br>**penguin** 0.2159 ◦<br><sub>Children giggle as**[ the]**</sub> |
| L21 | **tiger** 0.5000 ◦<br><sub>Everyone holds their breath when**[ the]**</sub><br>**airplane** 0.4841 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**truck** 0.4804 ◦<br><sub>With a loud beep,**[ the]**</sub> | **violin** 0.2532 ◦<br><sub>As**[ the]**</sub><br>**truck** 0.2531 ◦<br><sub>With a loud beep,**[ the]**</sub><br>**tiger** 0.2496 ◦<br><sub>Everyone holds their breath when**[ the]**</sub> |
| L27 | **tiger** 0.3996 ◦<br><sub>Everyone holds their breath when**[ the]**</sub><br>**truck** 0.3916 ◦<br><sub>With a loud beep,**[ the]**</sub><br>**airplane** 0.3776 ◦<br><sub>Racing down the runway,**[ the]**</sub> | **tiger** 0.2029 ◦<br><sub>Everyone holds their breath when**[ the]**</sub><br>**truck** 0.1989 ◦<br><sub>With a loud beep,**[ the]**</sub><br>**violin** 0.1757 ◦<br><sub>As**[ the]**</sub> |

</details>

<details><summary><b>clock</b> <sub>token 57 · position 56 · id 9042</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **chess** 0.5545<br><sub>At big tournaments, chess players sit silently with a ticking**[ clock]**</sub><br>**chess** 0.4091<br><sub>At big tournaments, chess players sit silently with a**[ ticking]**</sub><br>**lamp** 0.3866 ●<br><sub>A**[ lamp]**</sub> | **chess** 0.4585<br><sub>At big tournaments, chess players sit silently with a ticking**[ clock]**</sub><br>**rocket** 0.2492<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub><br>**chess** 0.2437<br><sub>At big tournaments, chess players sit silently with a**[ ticking]**</sub> |
| L14 | **chess** 0.5228<br><sub>At big tournaments, chess players sit silently with a ticking**[ clock]**</sub><br>**violin** 0.3998 ◦<br><sub>As the**[ bow]**</sub><br>**rocket** 0.3993<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub> | **chess** 0.3269<br><sub>At big tournaments, chess players sit silently with a ticking**[ clock]**</sub><br>**chess** 0.1962<br><sub>At big tournaments, chess players sit silently with a**[ ticking]**</sub><br>**rocket** 0.1592<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub> |
| L21 | **chess** 0.4476<br><sub>At big tournaments, chess players sit silently with a ticking**[ clock]**</sub><br>**taxi** 0.3380<br><sub>Inside the taxi, a small**[ meter]**</sub><br>**rocket** 0.2940<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub> | **chess** 0.4308<br><sub>At big tournaments, chess players sit silently with a ticking**[ clock]**</sub><br>**taxi** 0.2554<br><sub>Inside the taxi, a small**[ meter]**</sub><br>**chess** 0.2340<br><sub>At big tournaments, chess players sit silently with a**[ ticking]**</sub> |
| L27 | **taxi** 0.3775<br><sub>Inside the taxi, a small**[ meter]**</sub><br>**chess** 0.3655<br><sub>At big tournaments, chess players sit silently with a ticking**[ clock]**</sub><br>**truck** 0.2840 ●<br><sub>With a loud beep, the**[ truck]**</sub> | **chess** 0.3212<br><sub>At big tournaments, chess players sit silently with a ticking**[ clock]**</sub><br>**taxi** 0.2924<br><sub>Inside the taxi, a small**[ meter]**</sub><br>**rocket** 0.1823<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub> |

</details>

<details><summary><b>struck</b> <sub>token 58 · position 57 · id 17948</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **piano** 0.3575<br><sub>Inside a grand piano, felt hammers**[ strike]**</sub><br>**ambulance** 0.3358 ◦<br><sub>When the siren w**[ails]**</sub><br>**train** 0.3132<br><sub>Children wave from the bridge as the train r**[umbles]**</sub> | **piano** 0.1723<br><sub>Inside a grand piano, felt hammers**[ strike]**</sub><br>**taxi** 0.1621<br><sub>Inside the taxi, a small meter**[ shows]**</sub><br>**baseball** 0.1528<br><sub>A baseball game usually lasts nine innings unless the score**[ is]**</sub> |
| L14 | **boat** 0.3918 ◦<br><sub>Tall white sails catch**[ the]**</sub><br>**lamp** 0.3843<br><sub>On the desk, a small lamp**[ shines]**</sub><br>**ambulance** 0.3798 ◦<br><sub>When the siren w**[ails]**</sub> | **piano** 0.1701<br><sub>Inside a grand piano, felt hammers**[ strike]**</sub><br>**lion** 0.1667<br><sub>A lion can sleep for most of the day and wake up at**[ dusk]**</sub><br>**chess** 0.1563<br><sub>At big tournaments, chess players sit silently with a ticking**[ clock]**</sub> |
| L21 | **basketball** 0.2670<br><sub>On city playgrounds, friends shoot basketball at outdoor hoops**[ until]**</sub><br>**kangaroo** 0.2652 ◦<br><sub>Just**[ after]**</sub><br>**lion** 0.2519<br><sub>A lion can sleep for most of the day and wake up**[ at]**</sub> | **basketball** 0.1884<br><sub>On city playgrounds, friends shoot basketball at outdoor hoops**[ until]**</sub><br>**kangaroo** 0.1829 ◦<br><sub>Just**[ after]**</sub><br>**owl** 0.1759<br><sub>Campers listen quietly for the hoot of an owl**[ after]**</sub> |
| L27 | **kangaroo** 0.3321 ◦<br><sub>Just**[ after]**</sub><br>**golf** 0.3129 ◦<br><sub>An astronaut once**[ hit]**</sub><br>**owl** 0.3068<br><sub>Deep in the forest, an owl rests in a hollow tree**[ during]**</sub> | **kangaroo** 0.1705 ◦<br><sub>Just**[ after]**</sub><br>**basketball** 0.1404<br><sub>On city playgrounds, friends shoot basketball at outdoor hoops**[ until]**</sub><br>**owl** 0.1374<br><sub>Deep in the forest, an owl rests in a hollow tree**[ during]**</sub> |

</details>

<details><summary><b>midnight</b> <sub>token 59 · position 58 · id 33433</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **train** 0.4406<br><sub>A sleeper train carries passengers through the**[ night]**</sub><br>**owl** 0.4323 ◦<br><sub>At**[ night]**</sub><br>**hippo** 0.4323 ◦<br><sub>At**[ night]**</sub> | **saxophone** 0.2950 ◦<br><sub>On late**[-night]**</sub><br>**train** 0.2730<br><sub>A sleeper train carries passengers through the**[ night]**</sub><br>**hippo** 0.2251 ◦<br><sub>At**[ night]**</sub> |
| L14 | **train** 0.5290<br><sub>A sleeper train carries passengers through the**[ night]**</sub><br>**owl** 0.5229 ◦<br><sub>At**[ night]**</sub><br>**hippo** 0.5229 ◦<br><sub>At**[ night]**</sub> | **saxophone** 0.3447 ◦<br><sub>On late**[-night]**</sub><br>**owl** 0.2954 ◦<br><sub>At**[ night]**</sub><br>**hippo** 0.2954 ◦<br><sub>At**[ night]**</sub> |
| L21 | **balloon** 0.4373<br><sub>High over the countryside, a hot air balloon drifts slowly at**[ sunrise]**</sub><br>**rocket** 0.4325<br><sub>Crowds gather on the beach to watch a rocket launch at**[ dawn]**</sub><br>**hippo** 0.4232 ◦<br><sub>At**[ night]**</sub> | **hippo** 0.2838 ◦<br><sub>At**[ night]**</sub><br>**owl** 0.2838 ◦<br><sub>At**[ night]**</sub><br>**saxophone** 0.2694 ◦<br><sub>On late**[-night]**</sub> |
| L27 | **soccer** 0.4847 ◦<br><sub>On Saturday**[ mornings]**</sub><br>**owl** 0.4845 ◦<br><sub>At**[ night]**</sub><br>**hippo** 0.4845 ◦<br><sub>At**[ night]**</sub> | **hippo** 0.2383 ◦<br><sub>At**[ night]**</sub><br>**owl** 0.2383 ◦<br><sub>At**[ night]**</sub><br>**soccer** 0.2066 ◦<br><sub>On Saturday**[ mornings]**</sub> |

</details>

<details><summary><b>,</b> <sub>token 60 · position 59 · id 11</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **saxophone** 0.5576 ◦<br><sub>On late-night city streets**[,]**</sub><br>**tractor** 0.5452 ◦<br><sub>At harvest time**[,]**</sub><br>**hippo** 0.5382 ◦<br><sub>At night**[,]**</sub> | **owl** 0.1984 ◦<br><sub>At night**[,]**</sub><br>**hippo** 0.1984 ◦<br><sub>At night**[,]**</sub><br>**violin** 0.1922 ◦<br><sub>As the bow glides across its strings**[,]**</sub> |
| L14 | **robin** 0.4211 ◦<br><sub>Early in the morning**[,]**</sub><br>**truck** 0.4080 ◦<br><sub>With a loud beep**[,]**</sub><br>**rocket** 0.4049 ◦<br><sub>With a mighty roar**[,]**</sub> | **robin** 0.1430 ◦<br><sub>Early in the morning**[,]**</sub><br>**truck** 0.1369 ◦<br><sub>With a loud beep**[,]**</sub><br>**duck** 0.1327 ◦<br><sub>Each autumn**[,]**</sub> |
| L21 | **rocket** 0.2865 ◦<br><sub>At the launch pad**[,]**</sub><br>**airplane** 0.2817 ◦<br><sub>High above the clouds**[,]**</sub><br>**submarine** 0.2755 ◦<br><sub>At the naval base**[,]**</sub> | **submarine** 0.1423<br><sub>Deep below the ocean waves, a submarine travels quietly through the dark**[.]**</sub><br>**truck** 0.1390 ◦<br><sub>With a loud beep**[,]**</sub><br>**airplane** 0.1281 ◦<br><sub>High above the clouds**[,]**</sub> |
| L27 | **submarine** 0.2331 ◦<br><sub>At the naval base**[,]**</sub><br>**rocket** 0.2247 ◦<br><sub>At the launch pad**[,]**</sub><br>**airplane** 0.2246 ◦<br><sub>High above the clouds**[,]**</sub> | **submarine** 0.1116 ◦<br><sub>At the naval base**[,]**</sub><br>**potato** 0.0993<br><sub>French fries and mashed potato**[ are]**</sub><br>**monkey** 0.0867 ◦<br><sub>In many cartoons**[,]**</sub> |

</details>

<details><summary><b>agents</b> <sub>token 61 · position 60 · id 13307</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **motorcycle** 0.5261 ◦<br><sub>Police**[ officers]**</sub><br>**submarine** 0.5084<br><sub>A tiny research submarine can carry**[ scientists]**</sub><br>**karate** 0.5048<br><sub>In a quiet practice hall, karate**[ students]**</sub> | **motorcycle** 0.1969 ◦<br><sub>Police**[ officers]**</sub><br>**yo-yo** 0.1639 ◦<br><sub>Astronaut**[s]**</sub><br>**karate** 0.1579<br><sub>In a quiet practice hall, karate**[ students]**</sub> |
| L14 | **archery** 0.3574 ◦<br><sub>In old legends,**[ heroes]**</sub><br>**motorcycle** 0.3499 ◦<br><sub>Police**[ officers]**</sub><br>**karate** 0.3494<br><sub>In a quiet practice hall, karate**[ students]**</sub> | **golf** 0.1422<br><sub>On a green rolling course, golf players walk from**[ hole]**</sub><br>**surfing** 0.1347 ◦<br><sub>On the north shores of**[ island]**</sub><br>**xylophone** 0.1327<br><sub>The name xylophone comes from Greek**[ words]**</sub> |
| L21 | **motorcycle** 0.3075 ◦<br><sub>Police**[ officers]**</sub><br>**trampoline** 0.2985 ◦<br><sub>Olympic**[ athletes]**</sub><br>**yo-yo** 0.2917 ◦<br><sub>Astronaut**[s]**</sub> | **violin** 0.1410 ◦<br><sub>Two curved openings shaped like the**[ letter]**</sub><br>**motorcycle** 0.1355 ◦<br><sub>Police**[ officers]**</sub><br>**yo-yo** 0.1240 ◦<br><sub>Astronaut**[s]**</sub> |
| L27 | **strawberry** 0.3152<br><sub>Each strawberry carries**[ about]**</sub><br>**pineapple** 0.3066 ◦<br><sub>It takes**[ about]**</sub><br>**trumpet** 0.3035<br><sub>Uncoiled, the brass tubing of a trumpet stretches**[ about]**</sub> | **ambulance** 0.1299<br><sub>Children learn to call for an ambulance by dial**[ing]**</sub><br>**trumpet** 0.1097<br><sub>Uncoiled, the brass tubing of a trumpet stretches**[ about]**</sub><br>**ukulele** 0.1001 ◦<br><sub>At summer camp,**[ friends]**</sub> |

</details>

<details><summary><b>␣</b> <sub>token 62 · position 61 · id 220</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **archery** 0.3387 ◦<br><sub>In old legends, heroes**[ in]**</sub><br>**penguin** 0.3209 ◦<br><sub>Cartoons often show the**[ p]**</sub><br>**penguin** 0.3181 ◦<br><sub>Like a tiny waiter in a tuxedo, the**[ p]**</sub> | **archery** 0.1213 ◦<br><sub>In old legends, heroes**[ in]**</sub><br>**marbles** 0.1144<br><sub>Friends trade marbles at recess, swapping cat's**[-]**</sub><br>**carrot** 0.1069<br><sub>Eating a carrot gives the body**[ vitamin]**</sub> |
| L14 | **zebra** 0.2949 ◦<br><sub>A baby**[ z]**</sub><br>**penguin** 0.2838 ◦<br><sub>At the aquarium, the**[ p]**</sub><br>**banjo** 0.2816 ◦<br><sub>In bluegrass bands,**[ the]**</sub> | **karate** 0.1162 ◦<br><sub>On the islands**[ of]**</sub><br>**archery** 0.1076 ◦<br><sub>In old legends, heroes**[ in]**</sub><br>**tennis** 0.0960<br><sub>Scoring in tennis uses odd words like love**[,]**</sub> |
| L21 | **motorcycle** 0.3543 ◦<br><sub>The rider**[ of]**</sub><br>**submarine** 0.3362 ◦<br><sub>A tall tower**[ called]**</sub><br>**train** 0.3289 ◦<br><sub>Before leaving the station,**[ the]**</sub> | **strawberry** 0.1256 ◦<br><sub>At pick-your**[-]**</sub><br>**parrot** 0.1155 ◦<br><sub>Two toes point forward and**[ two]**</sub><br>**yo-yo** 0.1138<br><sub>A famous yo-yo trick called walk the dog rolls**[ the]**</sub> |
| L27 | **checkers** 0.2436<br><sub>A checkers board has red**[ and]**</sub><br>**parrot** 0.2408<br><sub>In pirate stories, a parrot often sits on the**[ captain]**</sub><br>**motorcycle** 0.2334 ◦<br><sub>The rider**[ of]**</sub> | **parrot** 0.0820 ◦<br><sub>Two toes point forward and**[ two]**</sub><br>**monkey** 0.0724<br><sub>A playful monkey leaps from branch**[ to]**</sub><br>**pineapple** 0.0718<br><sub>A pineapple is really many small fruits joined together**[ into]**</sub> |

</details>

<details open><summary><b>001</b> <sub>token 63 · position 62 · id 4119</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.2561 ◦<br><sub>In the orchestra, the**[ first]**</sub><br>**archery** 0.2499 ◦<br><sub>In old legends,**[ heroes]**</sub><br>**owl** 0.2477 ●<br><sub>In many stories, the**[ owl]**</sub> | **violin** 0.1184 ◦<br><sub>In the orchestra, the**[ first]**</sub><br>**drum** 0.1148<br><sub>At the school concert, the drum player counts in the**[ first]**</sub><br>**karate** 0.1029 ◦<br><sub>On the islands of**[ Ok]**</sub> |
| L14 | **volleyball** 0.2580 ◦<br><sub>On sandy beaches, teams of**[ two]**</sub><br>**violin** 0.2371 ◦<br><sub>In the orchestra, the**[ first]**</sub><br>**drum** 0.2248<br><sub>At the school concert, the drum**[ player]**</sub> | **canoe** 0.1389<br><sub>A canoe is long and narrow with pointed ends at the**[ front]**</sub><br>**volleyball** 0.1333 ◦<br><sub>On sandy beaches, teams of**[ two]**</sub><br>**piano** 0.1183<br><sub>The piano was named for its power to play both**[ soft]**</sub> |
| L21 | **submarine** 0.2353<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**cello** 0.2289<br><sub>On stage, the cello**[ player]**</sub><br>**motorcycle** 0.2273 ◦<br><sub>Police**[ officers]**</sub> | **piano** 0.2003<br><sub>The piano was named for its power to play both**[ soft]**</sub><br>**canoe** 0.1593<br><sub>A canoe is long and narrow with pointed ends at the**[ front]**</sub><br>**cello** 0.1583<br><sub>The cello can play both low bass**[ lines]**</sub> |
| L27 | **canoe** 0.3643 ◦<br><sub>With gentle**[ strokes]**</sub><br>**rocket** 0.3396 ◦<br><sub>With a mighty**[ roar]**</sub><br>**cello** 0.3382<br><sub>Movie soundtracks often use the cello to make a scene feel**[ calm]**</sub> | **karate** 0.1600 ◦<br><sub>Strong kicks, quick blocks**[,]**</sub><br>**zebra** 0.1397 ◦<br><sub>**[<\|begin_of_text\|>]**</sub><br>**zebra** 0.1397 ◦<br><sub>**[<\|begin_of_text\|>]**</sub> |

</details>

<details><summary><b>and</b> <sub>token 64 · position 63 · id 323</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **flamingo** 0.4407<br><sub>A shallow zoo pond gives the flamingo**[ and]**</sub><br>**accordion** 0.3768 ◦<br><sub>At festivals in France**[ and]**</sub><br>**potato** 0.3727 ◦<br><sub>French fries**[ and]**</sub> | **flamingo** 0.2546<br><sub>A shallow zoo pond gives the flamingo**[ and]**</sub><br>**checkers** 0.2265<br><sub>A checkers board has red**[ and]**</sub><br>**accordion** 0.2162 ◦<br><sub>At festivals in France**[ and]**</sub> |
| L14 | **flamingo** 0.4125<br><sub>A shallow zoo pond gives the flamingo**[ and]**</sub><br>**checkers** 0.4036<br><sub>A checkers board has red**[ and]**</sub><br>**piano** 0.3896<br><sub>A piano has a long row of black**[ and]**</sub> | **checkers** 0.2063<br><sub>A checkers board has red**[ and]**</sub><br>**flamingo** 0.1883<br><sub>A shallow zoo pond gives the flamingo**[ and]**</sub><br>**piano** 0.1844<br><sub>A piano has a long row of black**[ and]**</sub> |
| L21 | **swan** 0.4059 ◦<br><sub>Black feathers**[ and]**</sub><br>**parrot** 0.4040 ◦<br><sub>Bright green, red,**[ and]**</sub><br>**chess** 0.3986 ◦<br><sub>Uncles**[ and]**</sub> | **guitar** 0.1722<br><sub>Around the campfire, a guitar is passed from friend**[ to]**</sub><br>**monkey** 0.1586<br><sub>A playful monkey leaps from branch**[ to]**</sub><br>**sandcastle** 0.1582 ◦<br><sub>Brothers**[ and]**</sub> |
| L27 | **strawberry** 0.4314<br><sub>Each strawberry carries**[ about]**</sub><br>**camel** 0.4280<br><sub>A camel has long legs, thick eyelashes, and one**[ or]**</sub><br>**motorcycle** 0.4233 ◦<br><sub>The rider**[ of]**</sub> | **monkey** 0.1318<br><sub>A playful monkey leaps from branch**[ to]**</sub><br>**sandcastle** 0.1209 ◦<br><sub>Brothers**[ and]**</sub><br>**camel** 0.1103<br><sub>A camel has long legs, thick eyelashes, and one**[ or]**</sub> |

</details>

<details><summary><b>␣</b> <sub>token 65 · position 64 · id 220</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **strawberry** 0.4377 ◦<br><sub>At pick-your**[-]**</sub><br>**skating** 0.4329<br><sub>The earliest skating blades were carved from animal bones thousands**[ of]**</sub><br>**trampoline** 0.4184 ◦<br><sub>Parents remind kids that only one jumper at**[ a]**</sub> | **karate** 0.2625<br><sub>On the islands of Okinawa, karate began hundreds**[ of]**</sub><br>**skating** 0.2594<br><sub>The earliest skating blades were carved from animal bones thousands**[ of]**</sub><br>**strawberry** 0.2588 ◦<br><sub>At pick-your**[-]**</sub> |
| L14 | **ambulance** 0.3811<br><sub>An ambulance has flashing red lights and a loud**[ s]**</sub><br>**drum** 0.3797<br><sub>In the marching band, a bass drum booms at the front of**[ the]**</sub><br>**banana** 0.3765<br><sub>In cartoons, someone always slips on a banana peel left on**[ the]**</sub> | **submarine** 0.2045<br><sub>A tiny research submarine can carry scientists to the deepest parts of**[ the]**</sub><br>**banana** 0.2014<br><sub>In cartoons, someone always slips on a banana peel left on**[ the]**</sub><br>**ambulance** 0.1988<br><sub>An ambulance has flashing red lights and a loud**[ s]**</sub> |
| L21 | **trampoline** 0.3335 ◦<br><sub>Parents remind kids that only one jumper at**[ a]**</sub><br>**volleyball** 0.3288<br><sub>Crowds cheer as the volleyball flies back**[ and]**</sub><br>**strawberry** 0.3267 ◦<br><sub>At pick-your**[-]**</sub> | **kite** 0.1868 ◦<br><sub>Families pack snacks and spend windy after**[no]**</sub><br>**harp** 0.1783<br><sub>People have played the harp for thousands**[ of]**</sub><br>**volleyball** 0.1713<br><sub>Crowds cheer as the volleyball flies back**[ and]**</sub> |
| L27 | **pinwheel** 0.1860<br><sub>People have made a pinwheel from paper and pins for hundreds**[ of]**</sub><br>**apple** 0.1735<br><sub>There are thousands of kinds of apple grown around**[ the]**</sub><br>**trampoline** 0.1730 ◦<br><sub>Parents remind kids that only one jumper at**[ a]**</sub> | **pinwheel** 0.1271<br><sub>People have made a pinwheel from paper and pins for hundreds**[ of]**</sub><br>**karate** 0.1108<br><sub>On the islands of Okinawa, karate began hundreds**[ of]**</sub><br>**harp** 0.1016<br><sub>People have played the harp for thousands**[ of]**</sub> |

</details>

<details open><summary><b>002</b> <sub>token 66 · position 65 · id 6726</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **camel** 0.2768<br><sub>A camel has long legs, thick eyelashes, and one or**[ two]**</sub><br>**volleyball** 0.2767 ◦<br><sub>On sandy beaches, teams of**[ two]**</sub><br>**rhino** 0.2715<br><sub>On its nose, a rhino carries one or**[ two]**</sub> | **rhino** 0.1714<br><sub>On its nose, a rhino carries one or**[ two]**</sub><br>**camel** 0.1692<br><sub>A camel has long legs, thick eyelashes, and one or**[ two]**</sub><br>**parrot** 0.1653 ◦<br><sub>Bright green, red, and**[ blue]**</sub> |
| L14 | **submarine** 0.3148<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**volleyball** 0.3114 ◦<br><sub>On sandy beaches, teams of**[ two]**</sub><br>**karate** 0.2957<br><sub>In a quiet practice hall, karate**[ students]**</sub> | **volleyball** 0.1324 ◦<br><sub>On sandy beaches, teams of**[ two]**</sub><br>**seesaw** 0.1314 ◦<br><sub>Two**[ friends]**</sub><br>**parrot** 0.1275 ◦<br><sub>Bright green, red, and**[ blue]**</sub> |
| L21 | **submarine** 0.3219<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**soccer** 0.2892<br><sub>In giant stadiums, crowds of fans cheer as soccer**[ teams]**</sub><br>**canoe** 0.2727 ◦<br><sub>Two**[ people]**</sub> | **volleyball** 0.1666 ◦<br><sub>On sandy beaches, teams of**[ two]**</sub><br>**canoe** 0.1530 ◦<br><sub>Two**[ people]**</sub><br>**seesaw** 0.1527 ◦<br><sub>Two**[ friends]**</sub> |
| L27 | **submarine** 0.2798<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**golf** 0.2310 ◦<br><sub>An astronaut**[ once]**</sub><br>**harmonica** 0.2310 ◦<br><sub>An astronaut**[ once]**</sub> | **submarine** 0.1895<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**canoe** 0.1639 ◦<br><sub>Two**[ people]**</sub><br>**volleyball** 0.1575 ◦<br><sub>On sandy beaches,**[ teams]**</sub> |

</details>

<details><summary><b>,</b> <sub>token 67 · position 66 · id 11</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **archery** 0.4304<br><sub>In archery, a bow**[,]**</sub><br>**koala** 0.3987<br><sub>Each young koala**[,]**</sub><br>**archery** 0.3980 ◦<br><sub>In old legends, heroes**[ in]**</sub> | **archery** 0.2471<br><sub>In archery, a bow**[,]**</sub><br>**koala** 0.2427<br><sub>Each young koala**[,]**</sub><br>**swimming** 0.2086 ◦<br><sub>Goggles,**[ a]**</sub> |
| L14 | **koala** 0.3879<br><sub>Each young koala**[,]**</sub><br>**airplane** 0.3668 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**archery** 0.3540 ◦<br><sub>In old legends, heroes**[ in]**</sub> | **koala** 0.2064<br><sub>Each young koala**[,]**</sub><br>**archery** 0.1644<br><sub>In archery, a bow**[,]**</sub><br>**archery** 0.1522 ◦<br><sub>In old legends, heroes**[ in]**</sub> |
| L21 | **airplane** 0.3102 ◦<br><sub>Racing down the runway**[,]**</sub><br>**koala** 0.3020<br><sub>Each young koala**[,]**</sub><br>**airplane** 0.2915 ◦<br><sub>High above the clouds**[,]**</sub> | **koala** 0.1846<br><sub>Each young koala**[,]**</sub><br>**sandcastle** 0.1531<br><sub>Brothers and sisters team up to dig a sandcastle moat before lunch**[.]**</sub><br>**airplane** 0.1383 ◦<br><sub>Racing down the runway**[,]**</sub> |
| L27 | **koala** 0.2478<br><sub>Each young koala**[,]**</sub><br>**airplane** 0.2361 ◦<br><sub>Racing down the runway**[,]**</sub><br>**airplane** 0.2355 ◦<br><sub>High above the clouds**[,]**</sub> | **koala** 0.1776<br><sub>Each young koala**[,]**</sub><br>**swan** 0.1442<br><sub>In a famous ballet, every swan is played by a**[ dancer]**</sub><br>**potato** 0.1402<br><sub>French fries and mashed potato**[ are]**</sub> |

</details>

<details><summary><b>cod</b> <sub>token 68 · position 67 · id 20950</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **karate** 0.3015 ◦<br><sub>In a quiet practice hall,**[ kar]**</sub><br>**archery** 0.2975 ◦<br><sub>In Bhutan,**[ arch]**</sub><br>**swan** 0.2953<br><sub>A baby swan is called a**[ cy]**</sub> | **koala** 0.1736<br><sub>Each young koala,**[ called]**</sub><br>**accordion** 0.1699<br><sub>The accordion is sometimes**[ nicknamed]**</sub><br>**basketball** 0.1649<br><sub>Players bounce the ball while running, which basketball fans**[ call]**</sub> |
| L14 | **dominoes** 0.2690 ◦<br><sub>On park benches in the sun, neighbors slap down**[ dom]**</sub><br>**swan** 0.2676<br><sub>A baby swan is called a**[ cy]**</sub><br>**karate** 0.2665 ◦<br><sub>In a quiet practice hall,**[ kar]**</sub> | **rocket** 0.1414<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub><br>**chess** 0.1408<br><sub>In quiet parks, old friends play chess on**[ boards]**</sub><br>**koala** 0.1395<br><sub>Each young koala,**[ called]**</sub> |
| L21 | **xylophone** 0.2593 ◦<br><sub>T**[od]**</sub><br>**truck** 0.2593 ◦<br><sub>T**[od]**</sub><br>**drum** 0.2593 ◦<br><sub>T**[od]**</sub> | **xylophone** 0.2039 ◦<br><sub>T**[od]**</sub><br>**truck** 0.2039 ◦<br><sub>T**[od]**</sub><br>**drum** 0.2039 ◦<br><sub>T**[od]**</sub> |
| L27 | **crayon** 0.3081<br><sub>On restaurant kids' menus, a small crayon pack comes with the**[ plac]**</sub><br>**whistle** 0.2933 ◦<br><sub>At the pool, the**[ lif]**</sub><br>**gorilla** 0.2608<br><sub>The gorilla is the largest of all the great**[ ap]**</sub> | **crayon** 0.2264<br><sub>On restaurant kids' menus, a small crayon pack comes with the**[ plac]**</sub><br>**whistle** 0.2030 ◦<br><sub>At the pool, the**[ lif]**</sub><br>**koala** 0.1753 ◦<br><sub>**[Guid]**</sub> |

</details>

<details><summary><b>enames</b> <sub>token 69 · position 68 · id 34054</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **accordion** 0.3732<br><sub>The accordion is sometimes**[ nicknamed]**</sub><br>**piano** 0.2799<br><sub>The piano was**[ named]**</sub><br>**koala** 0.2776<br><sub>Each young koala,**[ called]**</sub> | **accordion** 0.2966<br><sub>The accordion is sometimes**[ nicknamed]**</sub><br>**basketball** 0.1985<br><sub>Players bounce the ball while running, which basketball fans**[ call]**</sub><br>**koala** 0.1982<br><sub>Each young koala,**[ called]**</sub> |
| L14 | **ukulele** 0.2742 ◦<br><sub>The**[ name]**</sub><br>**hippo** 0.2742 ◦<br><sub>The**[ name]**</sub><br>**xylophone** 0.2742 ◦<br><sub>The**[ name]**</sub> | **ukulele** 0.2687 ◦<br><sub>The**[ name]**</sub><br>**xylophone** 0.2687 ◦<br><sub>The**[ name]**</sub><br>**hippo** 0.2687 ◦<br><sub>The**[ name]**</sub> |
| L21 | **ukulele** 0.3119 ◦<br><sub>The**[ name]**</sub><br>**hippo** 0.3119 ◦<br><sub>The**[ name]**</sub><br>**xylophone** 0.3119 ◦<br><sub>The**[ name]**</sub> | **ukulele** 0.2551 ◦<br><sub>The**[ name]**</sub><br>**xylophone** 0.2551 ◦<br><sub>The**[ name]**</sub><br>**hippo** 0.2551 ◦<br><sub>The**[ name]**</sub> |
| L27 | **ukulele** 0.2903 ◦<br><sub>The**[ name]**</sub><br>**xylophone** 0.2903 ◦<br><sub>The**[ name]**</sub><br>**hippo** 0.2903 ◦<br><sub>The**[ name]**</sub> | **ukulele** 0.2015 ◦<br><sub>The**[ name]**</sub><br>**hippo** 0.2015 ◦<br><sub>The**[ name]**</sub><br>**xylophone** 0.2015 ◦<br><sub>The**[ name]**</sub> |

</details>

<details><summary><b>"</b> <sub>token 70 · position 69 · id 330</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **accordion** 0.3918<br><sub>The accordion is sometimes nicknamed**[ the]**</sub><br>**lion** 0.3614<br><sub>In many stories, the lion is called**[ the]**</sub><br>**flute** 0.3291<br><sub>A tiny flute called**[ a]**</sub> | **accordion** 0.2422<br><sub>The accordion is sometimes nicknamed**[ the]**</sub><br>**lion** 0.2007<br><sub>In many stories, the lion is called**[ the]**</sub><br>**flute** 0.1898<br><sub>A tiny flute called**[ a]**</sub> |
| L14 | **flute** 0.3328<br><sub>A tiny flute called**[ a]**</sub><br>**koala** 0.3314<br><sub>Each young koala, called**[ a]**</sub><br>**flute** 0.3291<br><sub>Many kids start music class with a simple plastic flute called**[ a]**</sub> | **submarine** 0.2009 ◦<br><sub>A tall tower**[ called]**</sub><br>**yo-yo** 0.1862<br><sub>A famous yo-yo trick**[ called]**</sub><br>**koala** 0.1827<br><sub>Each young koala,**[ called]**</sub> |
| L21 | **swan** 0.3305 ◦<br><sub>Black feathers**[ and]**</sub><br>**koala** 0.3275 ◦<br><sub>Sharp curved claws help**[ the]**</sub><br>**swan** 0.3268 ◦<br><sub>Black feathers and**[ a]**</sub> | **koala** 0.1531 ◦<br><sub>Sharp curved claws help**[ the]**</sub><br>**tennis** 0.1481<br><sub>Scoring in tennis uses odd words**[ like]**</sub><br>**piano** 0.1446 ◦<br><sub>On a concert stage, the shiny**[ black]**</sub> |
| L27 | **koala** 0.1759 ◦<br><sub>Sharp curved claws help**[ the]**</sub><br>**penguin** 0.1732 ◦<br><sub>Although it has wings,**[ a]**</sub><br>**submarine** 0.1608 ◦<br><sub>A tall tower**[ called]**</sub> | **koala** 0.1143 ◦<br><sub>Sharp curved claws help**[ the]**</sub><br>**swan** 0.1031 ◦<br><sub>Black feathers**[ and]**</sub><br>**penguin** 0.0960 ◦<br><sub>Although it has wings,**[ a]**</sub> |

</details>

<details><summary><b>S</b> <sub>token 71 · position 70 · id 50</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **tambourine** 0.4594<br><sub>The jingles on a tambourine are called**[ z]**</sub><br>**tambourine** 0.4569 ◦<br><sub>**[S]**</sub><br>**bicycle** 0.4569 ◦<br><sub>**[S]**</sub> | **grape** 0.3092 ◦<br><sub>**[S]**</sub><br>**tambourine** 0.3092 ◦<br><sub>**[S]**</sub><br>**bicycle** 0.3092 ◦<br><sub>**[S]**</sub> |
| L14 | **penguin** 0.4492 ◦<br><sub>On slippery ice, a**[ p]**</sub><br>**zebra** 0.4461 ◦<br><sub>On the savanna, a**[ z]**</sub><br>**penguin** 0.4444 ◦<br><sub>Although it has wings, a**[ p]**</sub> | **grape** 0.1877 ◦<br><sub>**[S]**</sub><br>**tambourine** 0.1877 ◦<br><sub>**[S]**</sub><br>**bicycle** 0.1877 ◦<br><sub>**[S]**</sub> |
| L21 | **ambulance** 0.4998 ◦<br><sub>When the**[ s]**</sub><br>**tambourine** 0.4615 ◦<br><sub>**[S]**</sub><br>**bicycle** 0.4615 ◦<br><sub>**[S]**</sub> | **grape** 0.4296 ◦<br><sub>**[S]**</sub><br>**tambourine** 0.4296 ◦<br><sub>**[S]**</sub><br>**bicycle** 0.4296 ◦<br><sub>**[S]**</sub> |
| L27 | **ambulance** 0.3512<br><sub>An ambulance has flashing red lights and a loud**[ s]**</sub><br>**tambourine** 0.3486 ◦<br><sub>**[S]**</sub><br>**bicycle** 0.3486 ◦<br><sub>**[S]**</sub> | **grape** 0.4045 ◦<br><sub>**[S]**</sub><br>**bicycle** 0.4045 ◦<br><sub>**[S]**</sub><br>**tambourine** 0.4045 ◦<br><sub>**[S]**</sub> |

</details>

<details><summary><b>pect</b> <sub>token 72 · position 71 · id 1002</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **pumpkin** 0.4359 ◦<br><sub>S**[co]**</sub><br>**yo-yo** 0.4247 ◦<br><sub>A**[str]**</sub><br>**flute** 0.4170<br><sub>A tiny flute called a**[ pic]**</sub> | **flute** 0.2147<br><sub>A tiny flute called a**[ pic]**</sub><br>**pumpkin** 0.2011 ◦<br><sub>S**[co]**</sub><br>**yo-yo** 0.1865 ◦<br><sub>A**[str]**</sub> |
| L14 | **pumpkin** 0.4722 ◦<br><sub>S**[co]**</sub><br>**bicycle** 0.4510 ◦<br><sub>S**[que]**</sub><br>**grape** 0.4510 ◦<br><sub>S**[que]**</sub> | **pumpkin** 0.2367 ◦<br><sub>S**[co]**</sub><br>**yo-yo** 0.2202 ◦<br><sub>A**[str]**</sub><br>**bicycle** 0.2181 ◦<br><sub>S**[que]**</sub> |
| L21 | **lemon** 0.2322 ◦<br><sub>S**[que]**</sub><br>**bicycle** 0.2322 ◦<br><sub>S**[que]**</sub><br>**grape** 0.2322 ◦<br><sub>S**[que]**</sub> | **tiger** 0.1215<br><sub>Unlike most cats, the tiger enjoys**[ spl]**</sub><br>**crayon** 0.1204 ◦<br><sub>**[Fact]**</sub><br>**pineapple** 0.1098<br><sub>In warm sunny fields, a pineapple grows in the middle of a**[ sp]**</sub> |
| L27 | **lamp** 0.2412<br><sub>Long before electricity, an oil lamp burned with a small**[ flick]**</sub><br>**archery** 0.2042 ◦<br><sub>Colorful rings circle the bull**[sey]**</sub><br>**archery** 0.1974<br><sub>Campers cheer when a friend's archery arrow lands near the bull**[sey]**</sub> | **lamp** 0.1645<br><sub>Long before electricity, an oil lamp burned with a small**[ flick]**</sub><br>**archery** 0.1165<br><sub>Campers cheer when a friend's archery arrow lands near the bull**[sey]**</sub><br>**archery** 0.1098 ◦<br><sub>Colorful rings circle the bull**[sey]**</sub> |

</details>

<details><summary><b>er</b> <sub>token 73 · position 72 · id 261</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **tiger** 0.3358 ●<br><sub>Many sports teams pick the**[ tiger]**</sub><br>**robot** 0.3244 ●<br><sub>A playwright first used the word**[ robot]**</sub><br>**owl** 0.3096 ●<br><sub>In many stories, the**[ owl]**</sub> | **tiger** 0.1397 ●<br><sub>Many sports teams pick the**[ tiger]**</sub><br>**yo-yo** 0.1305<br><sub>A famous yo-yo trick called**[ walk]**</sub><br>**robot** 0.1296 ●<br><sub>A playwright first used the word**[ robot]**</sub> |
| L14 | **swan** 0.3229<br><sub>A baby swan is called a cyg**[net]**</sub><br>**monkey** 0.3190 ◦<br><sub>A how**[ler]**</sub><br>**saxophone** 0.3076 ●<br><sub>In a jazz band, the sax**[ophone]**</sub> | **swan** 0.1650<br><sub>A baby swan is called a cyg**[net]**</sub><br>**chess** 0.1534<br><sub>A chess board has sixty-four squares in a checkered pattern of**[ light]**</sub><br>**marbles** 0.1364<br><sub>Friends trade marbles at recess, swapping cat's-**[eyes]**</sub> |
| L21 | **piano** 0.3797<br><sub>The piano was named for its power to play both**[ soft]**</sub><br>**tiger** 0.3793 ●<br><sub>The large paws of a**[ tiger]**</sub><br>**eagle** 0.3768<br><sub>An eagle has broad wings, sharp tal**[ons]**</sub> | **piano** 0.1852<br><sub>The piano was named for its power to play both**[ soft]**</sub><br>**karate** 0.1842 ◦<br><sub>Strong kicks, quick blocks**[,]**</sub><br>**chess** 0.1837<br><sub>A chess board has sixty-four squares in a checkered pattern of**[ light]**</sub> |
| L27 | **parrot** 0.3599<br><sub>In pirate stories, a parrot often sits on the**[ captain]**</sub><br>**canoe** 0.3387 ◦<br><sub>With gentle**[ strokes]**</sub><br>**violin** 0.3374<br><sub>Tucked under the chin, the violin rests on the**[ player]**</sub> | **zebra** 0.1332 ◦<br><sub>**[<\|begin_of_text\|>]**</sub><br>**zebra** 0.1332 ◦<br><sub>**[<\|begin_of_text\|>]**</sub><br>**zebra** 0.1332 ◦<br><sub>**[<\|begin_of_text\|>]**</sub> |

</details>

<details><summary><b>"</b> <sub>token 74 · position 73 · id 1</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **tambourine** 0.3509<br><sub>The jingles on a tambourine are called zils**[,]**</sub><br>**owl** 0.3320<br><sub>Baby owl chicks are called owlets**[ and]**</sub><br>**tennis** 0.3214<br><sub>Scoring in tennis uses odd words like love, deuce**[,]**</sub> | **tambourine** 0.1915<br><sub>The jingles on a tambourine are called zils**[,]**</sub><br>**owl** 0.1795<br><sub>Baby owl chicks are called owlets**[ and]**</sub><br>**koala** 0.1737<br><sub>Each young koala, called a joey**[,]**</sub> |
| L14 | **saxophone** 0.2534 ●<br><sub>In a jazz band, the sax**[ophone]**</sub><br>**checkers** 0.2441<br><sub>A checkers board has**[ red]**</sub><br>**checkers** 0.2434<br><sub>In Britain and many other countries, people call checkers draught**[s]**</sub> | **checkers** 0.1704<br><sub>A checkers board has**[ red]**</sub><br>**chess** 0.1561<br><sub>A chess board has sixty-four squares in a checkered pattern of**[ light]**</sub><br>**canoe** 0.1402<br><sub>A canoe is long and narrow with pointed ends at the**[ front]**</sub> |
| L21 | **karate** 0.4171 ◦<br><sub>Strong kicks, quick blocks**[,]**</sub><br>**parrot** 0.3676 ◦<br><sub>Bright green, red**[,]**</sub><br>**cello** 0.3667<br><sub>The cello can play both low bass**[ lines]**</sub> | **karate** 0.2599 ◦<br><sub>Strong kicks, quick blocks**[,]**</sub><br>**canoe** 0.2255<br><sub>A canoe is long and narrow with pointed ends at the**[ front]**</sub><br>**chair** 0.2080<br><sub>A chair has four legs, a flat seat**[,]**</sub> |
| L27 | **karate** 0.5161 ◦<br><sub>Strong kicks, quick blocks**[,]**</sub><br>**canoe** 0.5083<br><sub>A canoe is long and narrow with pointed ends at the**[ front]**</sub><br>**cello** 0.5061<br><sub>Movie soundtracks often use the cello to make a scene feel**[ calm]**</sub> | **karate** 0.2336 ◦<br><sub>Strong kicks, quick blocks**[,]**</sub><br>**canoe** 0.1822<br><sub>A canoe is long and narrow with pointed ends at the**[ front]**</sub><br>**bed** 0.1673<br><sub>A bed has a soft mattress, a pillow**[,]**</sub> |

</details>

<details><summary><b>and</b> <sub>token 75 · position 74 · id 323</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **tennis** 0.4102<br><sub>Scoring in tennis uses odd words like love, deuce,**[ and]**</sub><br>**checkers** 0.3939<br><sub>A checkers board has red**[ and]**</sub><br>**zebra** 0.3892<br><sub>On the savanna, a zebra shows off its striped black**[ and]**</sub> | **checkers** 0.2649<br><sub>A checkers board has red**[ and]**</sub><br>**tennis** 0.2495<br><sub>Scoring in tennis uses odd words like love, deuce,**[ and]**</sub><br>**zebra** 0.2425<br><sub>On the savanna, a zebra shows off its striped black**[ and]**</sub> |
| L14 | **tennis** 0.3723<br><sub>Scoring in tennis uses odd words like love, deuce,**[ and]**</sub><br>**checkers** 0.3534<br><sub>A checkers board has red**[ and]**</sub><br>**parrot** 0.3474 ◦<br><sub>Bright green, red,**[ and]**</sub> | **xylophone** 0.2152<br><sub>The name xylophone comes from Greek words meaning wood**[ and]**</sub><br>**tennis** 0.1981<br><sub>Scoring in tennis uses odd words like love, deuce,**[ and]**</sub><br>**checkers** 0.1941<br><sub>A checkers board has red**[ and]**</sub> |
| L21 | **swan** 0.4010 ◦<br><sub>Black feathers**[ and]**</sub><br>**swan** 0.3736 ◦<br><sub>Black feathers and**[ a]**</sub><br>**parrot** 0.3723 ◦<br><sub>Bright green, red,**[ and]**</sub> | **yo-yo** 0.2131<br><sub>A famous yo-yo trick**[ called]**</sub><br>**ukulele** 0.1933<br><sub>The name ukulele is often said to**[ mean]**</sub><br>**robot** 0.1766 ◦<br><sub>A playwright first used the**[ word]**</sub> |
| L27 | **yo-yo** 0.4280<br><sub>A famous yo-yo trick**[ called]**</sub><br>**accordion** 0.4109<br><sub>The accordion is sometimes**[ nicknamed]**</sub><br>**flute** 0.3972<br><sub>A tiny flute**[ called]**</sub> | **xylophone** 0.2052<br><sub>The name xylophone comes from Greek words**[ meaning]**</sub><br>**yo-yo** 0.2029<br><sub>A famous yo-yo trick**[ called]**</sub><br>**karate** 0.1572<br><sub>The word karate**[ means]**</sub> |

</details>

<details><summary><b>"</b> <sub>token 76 · position 75 · id 330</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **banjo** 0.4307<br><sub>In bluegrass bands, the banjo plays alongside a fiddle and**[ a]**</sub><br>**chess** 0.4055<br><sub>Each chess player starts with sixteen pieces, including a king and**[ a]**</sub><br>**sofa** 0.3821<br><sub>Another name for a sofa is a couch or**[ a]**</sub> | **banjo** 0.2468<br><sub>In bluegrass bands, the banjo plays alongside a fiddle and**[ a]**</sub><br>**chess** 0.2288<br><sub>Each chess player starts with sixteen pieces, including a king and**[ a]**</sub><br>**sofa** 0.2068<br><sub>Another name for a sofa is a couch or**[ a]**</sub> |
| L14 | **tennis** 0.3628<br><sub>Scoring in tennis uses odd words like love, deuce,**[ and]**</sub><br>**sofa** 0.3464<br><sub>Another name for a sofa is a couch or**[ a]**</sub><br>**koala** 0.3391<br><sub>Each young koala, called**[ a]**</sub> | **tennis** 0.1801<br><sub>Scoring in tennis uses odd words like love, deuce,**[ and]**</sub><br>**koala** 0.1659<br><sub>Each young koala, called**[ a]**</sub><br>**sofa** 0.1471<br><sub>Another name for a sofa is a couch or**[ a]**</sub> |
| L21 | **swan** 0.3635 ◦<br><sub>Black feathers and**[ a]**</sub><br>**swan** 0.3633 ◦<br><sub>Black feathers**[ and]**</sub><br>**robin** 0.3489 ◦<br><sub>Tilting its head,**[ the]**</sub> | **penguin** 0.1419 ◦<br><sub>Although it has wings,**[ a]**</sub><br>**koala** 0.1348 ◦<br><sub>Sharp curved claws help**[ the]**</sub><br>**swan** 0.1329 ◦<br><sub>Black feathers**[ and]**</sub> |
| L27 | **penguin** 0.1747 ◦<br><sub>Although it has wings,**[ a]**</sub><br>**penguin** 0.1679 ◦<br><sub>Like**[ a]**</sub><br>**koala** 0.1667 ◦<br><sub>Sharp curved claws help**[ the]**</sub> | **penguin** 0.1002 ◦<br><sub>Like**[ a]**</sub><br>**swan** 0.0958 ◦<br><sub>Black feathers**[ and]**</sub><br>**tiger** 0.0955<br><sub>A tiger moves quietly through**[ the]**</sub> |

</details>

<details><summary><b>Night</b> <sub>token 77 · position 76 · id 51537</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **train** 0.4266<br><sub>A sleeper train carries passengers through the**[ night]**</sub><br>**owl** 0.4047 ◦<br><sub>At**[ night]**</sub><br>**hippo** 0.4047 ◦<br><sub>At**[ night]**</sub> | **train** 0.2770<br><sub>A sleeper train carries passengers through the**[ night]**</sub><br>**owl** 0.2527 ◦<br><sub>At**[ night]**</sub><br>**hippo** 0.2527 ◦<br><sub>At**[ night]**</sub> |
| L14 | **lamp** 0.5106 ◦<br><sub>Children who fear the dark often sleep with a little**[ night]**</sub><br>**train** 0.4210<br><sub>A sleeper train carries passengers through the**[ night]**</sub><br>**banjo** 0.3932<br><sub>At barn dances, a banjo keeps everyone stomping and spinning all**[ night]**</sub> | **lamp** 0.3503 ◦<br><sub>Children who fear the dark often sleep with a little**[ night]**</sub><br>**train** 0.2840<br><sub>A sleeper train carries passengers through the**[ night]**</sub><br>**saxophone** 0.2463 ◦<br><sub>On late**[-night]**</sub> |
| L21 | **lamp** 0.5498 ◦<br><sub>Children who fear the dark often sleep with a little**[ night]**</sub><br>**train** 0.4467<br><sub>A sleeper train carries passengers through the**[ night]**</sub><br>**hippo** 0.3975 ◦<br><sub>At**[ night]**</sub> | **lamp** 0.5042 ◦<br><sub>Children who fear the dark often sleep with a little**[ night]**</sub><br>**train** 0.4089<br><sub>A sleeper train carries passengers through the**[ night]**</sub><br>**hippo** 0.3820 ◦<br><sub>At**[ night]**</sub> |
| L27 | **lamp** 0.4119 ◦<br><sub>Children who fear the dark often sleep with a little**[ night]**</sub><br>**train** 0.3031<br><sub>A sleeper train carries passengers through the**[ night]**</sub><br>**hippo** 0.3031 ◦<br><sub>At**[ night]**</sub> | **lamp** 0.3292 ◦<br><sub>Children who fear the dark often sleep with a little**[ night]**</sub><br>**owl** 0.3187 ◦<br><sub>At**[ night]**</sub><br>**hippo** 0.3187 ◦<br><sub>At**[ night]**</sub> |

</details>

<details><summary><b>shade</b> <sub>token 78 · position 77 · id 87154</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **owl** 0.3427 ●<br><sub>In many stories, the**[ owl]**</sub><br>**sandcastle** 0.3259 ◦<br><sub>Small shells and seaw**[eed]**</sub><br>**owl** 0.3242 ●<br><sub>Campers listen quietly for the hoot of an**[ owl]**</sub> | **accordion** 0.1498<br><sub>The accordion is sometimes nicknamed the squeeze**[box]**</sub><br>**owl** 0.1436<br><sub>Baby owl chicks are called ow**[lets]**</sub><br>**flute** 0.1413 ◦<br><sub>Bird**[song]**</sub> |
| L14 | **lamp** 0.3401<br><sub>A lamp has a base, a bulb, and a**[ shade]**</sub><br>**cello** 0.3359<br><sub>In a string quartet, the cello sits beside the viol**[a]**</sub><br>**sofa** 0.3314<br><sub>Another name for a sofa is a couch or a set**[tee]**</sub> | **lamp** 0.2019<br><sub>A lamp has a base, a bulb, and a**[ shade]**</sub><br>**checkers** 0.1634<br><sub>A checkers board has red and**[ black]**</sub><br>**tambourine** 0.1548<br><sub>In music class, the teacher hands each child a tambourine or a sh**[aker]**</sub> |
| L21 | **lamp** 0.4394<br><sub>A lamp has a base, a bulb, and a**[ shade]**</sub><br>**owl** 0.4004<br><sub>Baby owl chicks are called ow**[lets]**</sub><br>**sofa** 0.3909<br><sub>Another name for a sofa is a couch or a set**[tee]**</sub> | **lamp** 0.2921<br><sub>A lamp has a base, a bulb, and a**[ shade]**</sub><br>**xylophone** 0.1784<br><sub>The name xylophone comes from Greek words meaning wood and**[ sound]**</sub><br>**tambourine** 0.1737<br><sub>In music class, the teacher hands each child a tambourine or a sh**[aker]**</sub> |
| L27 | **koala** 0.3587<br><sub>Each young koala, called a jo**[ey]**</sub><br>**accordion** 0.3529<br><sub>The accordion is sometimes nicknamed the squeeze**[box]**</sub><br>**canoe** 0.3460 ◦<br><sub>With gentle**[ strokes]**</sub> | **koala** 0.1802<br><sub>Each young koala, called a jo**[ey]**</sub><br>**lamp** 0.1566<br><sub>A lamp has a base, a bulb, and a**[ shade]**</sub><br>**xylophone** 0.1474<br><sub>The name xylophone comes from Greek words meaning wood and**[ sound]**</sub> |

</details>

<details><summary><b>,"</b> <sub>token 79 · position 78 · id 1359</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **koala** 0.4369<br><sub>Each young koala, called a joey**[,]**</sub><br>**marbles** 0.3222<br><sub>Friends trade marbles at recess, swapping cat's-eyes for shiny steelies**[.]**</sub><br>**panda** 0.3188<br><sub>A newborn panda is pink and tiny, about the size of a butter stick**[.]**</sub> | **koala** 0.3112<br><sub>Each young koala, called a joey**[,]**</sub><br>**tambourine** 0.1507<br><sub>The jingles on a tambourine are called zils,**[ and]**</sub><br>**rocket** 0.1477<br><sub>With a mighty roar, the rocket blasts off and climbs**[ toward]**</sub> |
| L14 | **submarine** 0.3239<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**sandcastle** 0.3050 ◦<br><sub>Brothers and sisters team up**[ to]**</sub><br>**karate** 0.3049<br><sub>In a quiet practice hall, karate**[ students]**</sub> | **violin** 0.1428 ◦<br><sub>Two curved openings shaped like the letter f**[ are]**</sub><br>**canoe** 0.1251<br><sub>Two people paddle on opposite sides to keep the canoe moving straight**[.]**</sub><br>**koala** 0.1160<br><sub>Each young koala, called a joey**[,]**</sub> |
| L21 | **submarine** 0.3373<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**soccer** 0.3018<br><sub>In giant stadiums, crowds of fans cheer as soccer**[ teams]**</sub><br>**karate** 0.2820<br><sub>In a quiet practice hall, karate**[ students]**</sub> | **submarine** 0.1626<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**volleyball** 0.1347 ◦<br><sub>On sandy beaches, teams of**[ two]**</sub><br>**canoe** 0.1340 ◦<br><sub>Two**[ people]**</sub> |
| L27 | **submarine** 0.2845<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**golf** 0.2303 ◦<br><sub>An astronaut**[ once]**</sub><br>**harmonica** 0.2303 ◦<br><sub>An astronaut**[ once]**</sub> | **submarine** 0.2056<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**volleyball** 0.1574 ◦<br><sub>On sandy beaches,**[ teams]**</sub><br>**golf** 0.1384 ◦<br><sub>An astronaut**[ once]**</sub> |

</details>

<details><summary><b>executed</b> <sub>token 80 · position 79 · id 16070</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **surfing** 0.3149 ◦<br><sub>Ancient Hawaiians**[ practiced]**</sub><br>**tambourine** 0.3131<br><sub>Singers sometimes tap a tambourine against their palm while they**[ perform]**</sub><br>**basketball** 0.3107 ◦<br><sub>On city playgrounds, friends**[ shoot]**</sub> | **tambourine** 0.1852<br><sub>Singers sometimes tap a tambourine against their palm while they**[ perform]**</sub><br>**surfing** 0.1556 ◦<br><sub>Ancient Hawaiians**[ practiced]**</sub><br>**yo-yo** 0.1533<br><sub>Kids practice yo-yo tricks for hours until they can**[ do]**</sub> |
| L14 | **yo-yo** 0.3295<br><sub>At contests in Japan, the best yo-yo players**[ perform]**</sub><br>**tennis** 0.3225<br><sub>On grass, clay, or hard courts, tennis players**[ hit]**</sub><br>**volleyball** 0.3175 ◦<br><sub>On sandy beaches, teams of two**[ play]**</sub> | **tambourine** 0.1549<br><sub>Singers sometimes tap a tambourine against their palm while they**[ perform]**</sub><br>**surfing** 0.1449 ◦<br><sub>Ancient Hawaiians**[ practiced]**</sub><br>**seesaw** 0.1403 ◦<br><sub>Two friends of similar weight keep**[ the]**</sub> |
| L21 | **yo-yo** 0.2656<br><sub>At contests in Japan, the best yo-yo players**[ perform]**</sub><br>**yo-yo** 0.2630<br><sub>Kids practice yo-yo tricks for hours until they can**[ do]**</sub><br>**dominoes** 0.2477<br><sub>Kids gasp as a whole room of falling dominoes clicks down**[ in]**</sub> | **seesaw** 0.1626<br><sub>Two friends of similar weight keep the seesaw going up and down smoothly**[.]**</sub><br>**violin** 0.1582 ◦<br><sub>Two curved openings shaped like the letter f are cut**[ into]**</sub><br>**canoe** 0.1517<br><sub>Two people paddle on opposite sides to keep the canoe moving straight**[.]**</sub> |
| L27 | **violin** 0.3171 ◦<br><sub>Two curved openings shaped like the letter f are cut**[ into]**</sub><br>**taxi** 0.3088 ◦<br><sub>The driver**[ of]**</sub><br>**giraffe** 0.2964 ◦<br><sub>Two small knobby horns sit on top**[ of]**</sub> | **dominoes** 0.1292<br><sub>Kids gasp as a whole room of falling dominoes clicks down**[ in]**</sub><br>**yo-yo** 0.1267<br><sub>Kids practice yo-yo tricks for hours until they can**[ do]**</sub><br>**yo-yo** 0.1254<br><sub>At contests in Japan, the best yo-yo players**[ perform]**</sub> |

</details>

<details><summary><b>a</b> <sub>token 81 · position 80 · id 264</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.4887<br><sub>As the bow glides across its strings, the violin sings**[ a]**</sub><br>**canoe** 0.4845 ◦<br><sub>Long ago, people carved**[ a]**</sub><br>**harmonica** 0.4727<br><sub>An astronaut once carried a harmonica into space and played**[ a]**</sub> | **kite** 0.2076 ◦<br><sub>People in China flew**[ a]**</sub><br>**canoe** 0.1951 ◦<br><sub>Long ago, people carved**[ a]**</sub><br>**flute** 0.1810 ◦<br><sub>On quiet mountain hillsides, shepherds once played**[ a]**</sub> |
| L14 | **baseball** 0.4718<br><sub>A leather glove helps a baseball fielder catch**[ a]**</sub><br>**helicopter** 0.4716 ◦<br><sub>Firefighters use**[ a]**</sub><br>**robin** 0.4714<br><sub>Early in the morning, a robin sings**[ a]**</sub> | **taxi** 0.1754 ◦<br><sub>The driver of**[ a]**</sub><br>**violin** 0.1631<br><sub>As the bow glides across its strings, the violin sings**[ a]**</sub><br>**baseball** 0.1615<br><sub>A leather glove helps a baseball fielder catch**[ a]**</sub> |
| L21 | **volleyball** 0.3783<br><sub>Crowds cheer as the volleyball flies back and forth in**[ a]**</sub><br>**helicopter** 0.3477<br><sub>On the roof of the hospital, a helicopter lands on**[ a]**</sub><br>**gorilla** 0.3430 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub> | **karate** 0.1716 ◦<br><sub>Strong kicks, quick blocks,**[ and]**</sub><br>**helicopter** 0.1571<br><sub>On the roof of the hospital, a helicopter lands on**[ a]**</sub><br>**volleyball** 0.1546<br><sub>Crowds cheer as the volleyball flies back and forth in**[ a]**</sub> |
| L27 | **volleyball** 0.3523<br><sub>Crowds cheer as the volleyball flies back and forth in**[ a]**</sub><br>**karate** 0.2870 ◦<br><sub>Strong kicks, quick blocks,**[ and]**</sub><br>**violin** 0.2755<br><sub>As the bow glides across its strings, the violin sings**[ a]**</sub> | **volleyball** 0.2199<br><sub>Crowds cheer as the volleyball flies back and forth in**[ a]**</sub><br>**karate** 0.1538 ◦<br><sub>Strong kicks, quick blocks,**[ and]**</sub><br>**dominoes** 0.1467<br><sub>Kids gasp as a whole room of falling dominoes clicks down**[ in]**</sub> |

</details>

<details><summary><b>flawless</b> <sub>token 82 · position 81 · id 69616</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **flamingo** 0.4757<br><sub>The neck of a flamingo bends into a**[ graceful]**</sub><br>**apple** 0.4405 ◦<br><sub>Students once gave their teacher a**[ polished]**</sub><br>**swan** 0.4390<br><sub>Snowy white feathers cover the swan, and its long neck bends**[ gracefully]**</sub> | **bowling** 0.3006 ◦<br><sub>A**[ perfect]**</sub><br>**karate** 0.2766<br><sub>Students repeat the same karate moves many times to make them**[ perfect]**</sub><br>**flamingo** 0.2572<br><sub>The neck of a flamingo bends into a**[ graceful]**</sub> |
| L14 | **flamingo** 0.4203<br><sub>The neck of a flamingo bends into a**[ graceful]**</sub><br>**swan** 0.3987<br><sub>Snowy white feathers cover the swan, and its long neck bends**[ gracefully]**</sub><br>**yo-yo** 0.3565<br><sub>At contests in Japan, the best yo-yo players perform**[ amazing]**</sub> | **swan** 0.2337<br><sub>Snowy white feathers cover the swan, and its long neck bends**[ gracefully]**</sub><br>**flamingo** 0.2308<br><sub>The neck of a flamingo bends into a**[ graceful]**</sub><br>**canoe** 0.1819<br><sub>With gentle strokes, the canoe slips**[ silently]**</sub> |
| L21 | **yo-yo** 0.2904<br><sub>At contests in Japan, the best yo-yo players perform**[ amazing]**</sub><br>**swan** 0.2742 ◦<br><sub>In a**[ famous]**</sub><br>**parrot** 0.2643 ◦<br><sub>A**[ clever]**</sub> | **swan** 0.1659 ◦<br><sub>In a**[ famous]**</sub><br>**yo-yo** 0.1646<br><sub>At contests in Japan, the best yo-yo players perform**[ amazing]**</sub><br>**skating** 0.1460 ◦<br><sub>Friends hold hands and laugh when they tumble**[ during]**</sub> |
| L27 | **harp** 0.2495 ◦<br><sub>In a**[ grand]**</sub><br>**swan** 0.2395 ◦<br><sub>In a**[ famous]**</sub><br>**yo-yo** 0.2251<br><sub>At contests in Japan, the best yo-yo players perform**[ amazing]**</sub> | **swan** 0.1532 ◦<br><sub>In a**[ famous]**</sub><br>**harp** 0.1411 ◦<br><sub>In a**[ grand]**</sub><br>**yo-yo** 0.1264<br><sub>At contests in Japan, the best yo-yo players perform**[ amazing]**</sub> |

</details>

<details><summary><b>extraction</b> <sub>token 83 · position 82 · id 33289</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **helicopter** 0.3573 ◦<br><sub>A**[ rescue]**</sub><br>**helicopter** 0.3437<br><sub>A rescue helicopter lowers a rope to lift people**[ out]**</sub><br>**helicopter** 0.3338<br><sub>Firefighters use a helicopter to**[ drop]**</sub> | **helicopter** 0.2127<br><sub>A rescue helicopter lowers a rope to lift people**[ out]**</sub><br>**helicopter** 0.1675<br><sub>Firefighters use a helicopter to**[ drop]**</sub><br>**taxi** 0.1562<br><sub>When someone waves from the curb, the taxi pulls over to pick them**[ up]**</sub> |
| L14 | **helicopter** 0.4292 ◦<br><sub>A**[ rescue]**</sub><br>**van** 0.4052 ◦<br><sub>On narrow neighborhood streets, a**[ delivery]**</sub><br>**helicopter** 0.4001<br><sub>A rescue helicopter lowers a rope to lift people**[ out]**</sub> | **helicopter** 0.2167<br><sub>A rescue helicopter lowers a rope to lift people**[ out]**</sub><br>**helicopter** 0.2132 ◦<br><sub>A**[ rescue]**</sub><br>**truck** 0.1833<br><sub>With a loud beep, the truck backs up slowly into the**[ loading]**</sub> |
| L21 | **helicopter** 0.4325 ◦<br><sub>A**[ rescue]**</sub><br>**rocket** 0.3413<br><sub>Crowds gather on the beach to watch a rocket**[ launch]**</sub><br>**truck** 0.3262 ◦<br><sub>A heavy**[ delivery]**</sub> | **helicopter** 0.3286 ◦<br><sub>A**[ rescue]**</sub><br>**helicopter** 0.1786<br><sub>A rescue helicopter lowers a rope to lift people**[ out]**</sub><br>**truck** 0.1727 ◦<br><sub>A heavy**[ delivery]**</sub> |
| L27 | **helicopter** 0.3932 ◦<br><sub>A**[ rescue]**</sub><br>**rocket** 0.3397<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub><br>**rocket** 0.3365<br><sub>Crowds gather on the beach to watch a rocket**[ launch]**</sub> | **helicopter** 0.2851 ◦<br><sub>A**[ rescue]**</sub><br>**rocket** 0.1635<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub><br>**rocket** 0.1578 ◦<br><sub>At the**[ launch]**</sub> |

</details>

<details><summary><b>mission</b> <sub>token 84 · position 83 · id 9131</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **bus** 0.3743 ◦<br><sub>On a field**[ trip]**</sub><br>**submarine** 0.3723 ●<br><sub>A tiny research**[ submarine]**</sub><br>**helicopter** 0.3669 ●<br><sub>A rescue**[ helicopter]**</sub> | **bus** 0.1937 ◦<br><sub>On a field**[ trip]**</sub><br>**bus** 0.1804 ◦<br><sub>On a field trip**[,]**</sub><br>**ambulance** 0.1420<br><sub>At the fire station, an ambulance waits ready for the next**[ call]**</sub> |
| L14 | **bus** 0.3626 ◦<br><sub>On a field**[ trip]**</sub><br>**gymnastics** 0.3507<br><sub>Young athletes cheer each other on during gymnastics**[ meets]**</sub><br>**skating** 0.3404<br><sub>On frozen lakes in winter, skating is a favorite outdoor**[ activity]**</sub> | **bus** 0.1737 ◦<br><sub>On a field**[ trip]**</sub><br>**bus** 0.1357<br><sub>A city bus follows the same**[ route]**</sub><br>**canoe** 0.1354<br><sub>With gentle strokes, the canoe slips**[ silently]**</sub> |
| L21 | **bus** 0.2997 ◦<br><sub>On a field**[ trip]**</sub><br>**checkers** 0.2790<br><sub>In cozy game cafes, friends sip cocoa over a long checkers**[ match]**</sub><br>**chair** 0.2666<br><sub>At birthday parties, kids walk around in musical chair**[ games]**</sub> | **bus** 0.1888 ◦<br><sub>On a field**[ trip]**</sub><br>**saxophone** 0.1325<br><sub>Cartoon cats in fancy hats sometimes play a cool saxophone**[ tune]**</sub><br>**chair** 0.1310<br><sub>At birthday parties, kids walk around in musical chair**[ games]**</sub> |
| L27 | **bus** 0.3826 ◦<br><sub>On a field**[ trip]**</sub><br>**monkey** 0.3505<br><sub>A playful monkey leaps from branch to**[ branch]**</sub><br>**airplane** 0.3483<br><sub>A large airplane can carry hundreds of passengers on a single**[ trip]**</sub> | **bus** 0.1690 ◦<br><sub>On a field**[ trip]**</sub><br>**saxophone** 0.1538<br><sub>Cartoon cats in fancy hats sometimes play a cool saxophone**[ tune]**</sub><br>**cello** 0.1390<br><sub>The cello can play both low bass lines and soaring high**[ melodies]**</sub> |

</details>

<details><summary><b>,</b> <sub>token 85 · position 84 · id 11</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **rocket** 0.4634<br><sub>At the launch pad, a rocket stands upright**[,]**</sub><br>**swan** 0.4545<br><sub>Before takeoff, a swan runs across the water**[,]**</sub><br>**canoe** 0.4336<br><sub>With gentle strokes, the canoe slips silently across the still water**[.]**</sub> | **rocket** 0.2296<br><sub>At the launch pad, a rocket stands upright**[,]**</sub><br>**swan** 0.1882<br><sub>Before takeoff, a swan runs across the water**[,]**</sub><br>**flute** 0.1876<br><sub>A tiny flute called a piccolo plays even higher**[,]**</sub> |
| L14 | **rocket** 0.4024<br><sub>With a mighty roar, the rocket blasts off**[ and]**</sub><br>**swan** 0.3842<br><sub>Before takeoff, a swan runs across the water**[,]**</sub><br>**rocket** 0.3768<br><sub>At the launch pad, a rocket stands upright**[,]**</sub> | **swan** 0.1820<br><sub>Before takeoff, a swan runs across the water**[,]**</sub><br>**rocket** 0.1779<br><sub>At the launch pad, a rocket stands upright**[,]**</sub><br>**carrot** 0.1672<br><sub>A raw carrot crunches loudly**[,]**</sub> |
| L21 | **helicopter** 0.3379<br><sub>Firefighters use a helicopter**[ to]**</sub><br>**van** 0.3017<br><sub>In the school parking lot, a van waits**[ to]**</sub><br>**rocket** 0.2979<br><sub>With a mighty roar, the rocket blasts off**[ and]**</sub> | **archery** 0.1730 ◦<br><sub>In old legends, heroes in the forest are famous**[ for]**</sub><br>**carrot** 0.1723<br><sub>A raw carrot crunches loudly**[,]**</sub><br>**helicopter** 0.1713<br><sub>Firefighters use a helicopter**[ to]**</sub> |
| L27 | **archery** 0.2549 ◦<br><sub>In old legends, heroes in the forest are famous**[ for]**</sub><br>**shelf** 0.2393<br><sub>A floating shelf hides its supports inside the wall**[,]**</sub><br>**helicopter** 0.2195<br><sub>Firefighters use a helicopter**[ to]**</sub> | **shelf** 0.1715<br><sub>A floating shelf hides its supports inside the wall**[,]**</sub><br>**archery** 0.1653 ◦<br><sub>In old legends, heroes in the forest are famous**[ for]**</sub><br>**monkey** 0.1579<br><sub>A clever monkey**[ can]**</sub> |

</details>

<details><summary><b>infiltr</b> <sub>token 86 · position 85 · id 43364</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **swan** 0.2842<br><sub>Before takeoff, a swan runs across the water,**[ fl]**</sub><br>**parrot** 0.2812<br><sub>A parrot uses its beak like a third foot when it**[ climbs]**</sub><br>**monkey** 0.2794<br><sub>Nimble hands and a curious face help a monkey**[ explore]**</sub> | **lion** 0.1746<br><sub>The sandy golden fur of a lion blends**[ in]**</sub><br>**saxophone** 0.1576 ◦<br><sub>A thin wooden reed**[ vibr]**</sub><br>**saxophone** 0.1440<br><sub>On late-night city streets, a saxophone solo**[ drift]**</sub> |
| L14 | **boat** 0.3235<br><sub>On a calm lake, a fishing boat**[ drift]**</sub><br>**motorcycle** 0.3084 ◦<br><sub>Police officers**[ patrol]**</sub><br>**balloon** 0.3073<br><sub>High over the countryside, a hot air balloon**[ drift]**</sub> | **lion** 0.1969<br><sub>The sandy golden fur of a lion blends**[ in]**</sub><br>**submarine** 0.1545<br><sub>A submarine uses sound waves called sonar to find its way**[ underwater]**</sub><br>**motorcycle** 0.1460 ◦<br><sub>Police officers**[ patrol]**</sub> |
| L21 | **balloon** 0.3454<br><sub>High over the countryside, a hot air balloon**[ drift]**</sub><br>**boat** 0.3415<br><sub>On a calm lake, a fishing boat**[ drift]**</sub><br>**saxophone** 0.3414 ◦<br><sub>A thin wooden reed**[ vibr]**</sub> | **saxophone** 0.2177 ◦<br><sub>A thin wooden reed**[ vibr]**</sub><br>**boat** 0.1893 ◦<br><sub>Expl**[or]**</sub><br>**basketball** 0.1606<br><sub>Players bounce the ball while running, which basketball fans call**[ drib]**</sub> |
| L27 | **saxophone** 0.4018 ◦<br><sub>A thin wooden reed**[ vibr]**</sub><br>**basketball** 0.3601 ◦<br><sub>In school gyms, sneakers**[ sque]**</sub><br>**basketball** 0.3321<br><sub>Players bounce the ball while running, which basketball fans call**[ drib]**</sub> | **saxophone** 0.3040 ◦<br><sub>A thin wooden reed**[ vibr]**</sub><br>**basketball** 0.2144 ◦<br><sub>In school gyms, sneakers**[ sque]**</sub><br>**trampoline** 0.1857<br><sub>The first trampoline was inspired by the safety nets used by circus ac**[rob]**</sub> |

</details>

<details><summary><b>ating</b> <sub>token 87 · position 86 · id 1113</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **penguin** 0.3503<br><sub>A hungry penguin dives deep**[ into]**</sub><br>**monkey** 0.3372<br><sub>Nimble hands and a curious face help a monkey**[ explore]**</sub><br>**submarine** 0.3359<br><sub>Deep below the ocean waves, a submarine travels quietly**[ through]**</sub> | **marbles** 0.1918<br><sub>Friends trade marbles at recess,**[ swapping]**</sub><br>**swan** 0.1767<br><sub>Before takeoff, a swan runs across the water, fl**[apping]**</sub><br>**soccer** 0.1678 ◦<br><sub>Players kick and pass with their feet, never**[ touching]**</sub> |
| L14 | **penguin** 0.4004<br><sub>A hungry penguin dives deep**[ into]**</sub><br>**helicopter** 0.3633<br><sub>A rescue helicopter lowers a rope to lift people out**[ of]**</sub><br>**motorcycle** 0.3612 ◦<br><sub>Police officers patrol**[ the]**</sub> | **penguin** 0.1592<br><sub>A hungry penguin dives deep**[ into]**</sub><br>**tennis** 0.1559 ◦<br><sub>Ball kids run**[ onto]**</sub><br>**submarine** 0.1549 ◦<br><sub>Museum visitors can climb**[ inside]**</sub> |
| L21 | **penguin** 0.3148<br><sub>A hungry penguin dives deep**[ into]**</sub><br>**helicopter** 0.3142 ◦<br><sub>On the roof**[ of]**</sub><br>**helicopter** 0.3080<br><sub>A rescue helicopter lowers a rope to lift people out**[ of]**</sub> | **piano** 0.1583 ◦<br><sub>Inside**[ a]**</sub><br>**saxophone** 0.1454<br><sub>On late-night city streets, a saxophone solo drifts**[ from]**</sub><br>**accordion** 0.1428 ◦<br><sub>Inside**[ an]**</sub> |
| L27 | **helicopter** 0.3303 ◦<br><sub>On the roof**[ of]**</sub><br>**gymnastics** 0.3268 ◦<br><sub>Soft blue mats cover the floor**[ of]**</sub><br>**tiger** 0.3205<br><sub>A tiger moves quietly**[ through]**</sub> | **owl** 0.1050 ◦<br><sub>Deep in the forest**[,]**</sub><br>**piano** 0.1049 ◦<br><sub>Inside**[ a]**</sub><br>**submarine** 0.1048<br><sub>Deep below the ocean waves, a submarine**[ travels]**</sub> |

</details>

<details><summary><b>the</b> <sub>token 88 · position 87 · id 279</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **penguin** 0.6320<br><sub>A hungry penguin dives deep into**[ the]**</sub><br>**motorcycle** 0.6202 ◦<br><sub>Police officers patrol**[ the]**</sub><br>**submarine** 0.6191<br><sub>Deep below the ocean waves, a submarine travels quietly through**[ the]**</sub> | **motorcycle** 0.2517 ◦<br><sub>Police officers patrol**[ the]**</sub><br>**shelf** 0.2288 ◦<br><sub>Dad needed a ladder to reach**[ the]**</sub><br>**ambulance** 0.2194 ◦<br><sub>During school visits, paramedics let kids peek inside**[ the]**</sub> |
| L14 | **penguin** 0.5577<br><sub>A hungry penguin dives deep into**[ the]**</sub><br>**tiger** 0.5414<br><sub>A tiger moves quietly through**[ the]**</sub><br>**canoe** 0.5381<br><sub>With gentle strokes, the canoe slips silently across**[ the]**</sub> | **motorcycle** 0.1839 ◦<br><sub>Police officers patrol**[ the]**</sub><br>**giraffe** 0.1748<br><sub>A hungry giraffe stretches up to pull leaves from**[ the]**</sub><br>**submarine** 0.1579<br><sub>Deep below the ocean waves, a submarine travels quietly through**[ the]**</sub> |
| L21 | **helicopter** 0.3882 ◦<br><sub>On the roof of**[ the]**</sub><br>**trampoline** 0.3823 ◦<br><sub>A tall safety net circles**[ the]**</sub><br>**van** 0.3791 ◦<br><sub>The sliding door of**[ the]**</sub> | **saxophone** 0.2132<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**penguin** 0.1688 ◦<br><sub>Like a tiny waiter in**[ a]**</sub><br>**van** 0.1681 ◦<br><sub>The sliding door of**[ the]**</sub> |
| L27 | **helicopter** 0.3030 ◦<br><sub>On the roof of**[ the]**</sub><br>**submarine** 0.2948 ◦<br><sub>Deep below**[ the]**</sub><br>**trampoline** 0.2923 ◦<br><sub>A tall safety net circles**[ the]**</sub> | **piano** 0.1595 ◦<br><sub>Inside**[ a]**</sub><br>**taxi** 0.1502 ◦<br><sub>Inside**[ the]**</sub><br>**bus** 0.1502 ◦<br><sub>Inside**[ the]**</sub> |

</details>

<details><summary><b>heavily</b> <sub>token 89 · position 88 · id 17345</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **rhino** 0.4444 ◦<br><sub>The**[ heavy]**</sub><br>**accordion** 0.4195 ◦<br><sub>Straps hold the**[ heavy]**</sub><br>**motorcycle** 0.4114 ◦<br><sub>In**[ heavy]**</sub> | **rhino** 0.2598 ◦<br><sub>The**[ heavy]**</sub><br>**motorcycle** 0.2204 ◦<br><sub>In**[ heavy]**</sub><br>**accordion** 0.1906 ◦<br><sub>Straps hold the**[ heavy]**</sub> |
| L14 | **motorcycle** 0.3914 ◦<br><sub>In**[ heavy]**</sub><br>**rhino** 0.3885 ◦<br><sub>The**[ heavy]**</sub><br>**accordion** 0.3750 ◦<br><sub>Straps hold the**[ heavy]**</sub> | **rhino** 0.2711 ◦<br><sub>The**[ heavy]**</sub><br>**motorcycle** 0.2561 ◦<br><sub>In**[ heavy]**</sub><br>**truck** 0.2257 ◦<br><sub>A**[ heavy]**</sub> |
| L21 | **motorcycle** 0.3220 ◦<br><sub>In**[ heavy]**</sub><br>**rhino** 0.3173 ◦<br><sub>The**[ heavy]**</sub><br>**truck** 0.3001 ◦<br><sub>A**[ heavy]**</sub> | **rhino** 0.2672 ◦<br><sub>The**[ heavy]**</sub><br>**motorcycle** 0.2620 ◦<br><sub>In**[ heavy]**</sub><br>**truck** 0.2466 ◦<br><sub>A**[ heavy]**</sub> |
| L27 | **rhino** 0.2828 ◦<br><sub>The**[ heavy]**</sub><br>**motorcycle** 0.2772 ◦<br><sub>In**[ heavy]**</sub><br>**sandcastle** 0.2764<br><sub>The tallest sandcastle**[ ever]**</sub> | **rhino** 0.1792 ◦<br><sub>The**[ heavy]**</sub><br>**motorcycle** 0.1662 ◦<br><sub>In**[ heavy]**</sub><br>**truck** 0.1581 ◦<br><sub>A**[ heavy]**</sub> |

</details>

<details><summary><b>guarded</b> <sub>token 90 · position 89 · id 64263</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **ostrich** 0.3531<br><sub>On some farms, an ostrich wanders a large**[ fenced]**</sub><br>**violin** 0.3298 ◦<br><sub>On a**[ busy]**</sub><br>**kangaroo** 0.3261<br><sub>When resting, the kangaroo leans back and balances on its**[ sturdy]**</sub> | **ostrich** 0.1811<br><sub>On some farms, an ostrich wanders a large**[ fenced]**</sub><br>**tennis** 0.1728<br><sub>At the park, two public tennis courts sit behind a tall**[ fence]**</sub><br>**motorcycle** 0.1532 ◦<br><sub>Police officers**[ patrol]**</sub> |
| L14 | **ostrich** 0.3836<br><sub>On some farms, an ostrich wanders a large**[ fenced]**</sub><br>**motorcycle** 0.3498 ◦<br><sub>Police officers patrol**[ the]**</sub><br>**eagle** 0.3402<br><sub>Bird watchers use binoculars to follow an eagle circling over**[ the]**</sub> | **parrot** 0.1398<br><sub>With its strong beak, the parrot cracks open**[ hard]**</sub><br>**ostrich** 0.1363<br><sub>On some farms, an ostrich wanders a large**[ fenced]**</sub><br>**motorcycle** 0.1331 ◦<br><sub>Police officers patrol**[ the]**</sub> |
| L21 | **trampoline** 0.3378 ◦<br><sub>A tall safety net circles**[ the]**</sub><br>**helicopter** 0.3279 ◦<br><sub>On the roof of**[ the]**</sub><br>**van** 0.3269 ◦<br><sub>The sliding door of**[ the]**</sub> | **van** 0.1770 ◦<br><sub>The sliding door of**[ the]**</sub><br>**helicopter** 0.1639 ◦<br><sub>On the roof of**[ the]**</sub><br>**piano** 0.1599 ◦<br><sub>Inside a**[ grand]**</sub> |
| L27 | **helicopter** 0.2481 ◦<br><sub>On the roof of**[ the]**</sub><br>**trampoline** 0.2408 ◦<br><sub>A tall safety net circles**[ the]**</sub><br>**piano** 0.2406 ◦<br><sub>Inside a**[ grand]**</sub> | **helicopter** 0.1836 ◦<br><sub>On the roof of**[ the]**</sub><br>**van** 0.1730 ◦<br><sub>The sliding door of**[ the]**</sub><br>**trampoline** 0.1619 ◦<br><sub>A tall safety net circles**[ the]**</sub> |

</details>

<details><summary><b>facility</b> <sub>token 91 · position 90 · id 12764</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **helicopter** 0.5230 ◦<br><sub>On the roof of the**[ hospital]**</sub><br>**submarine** 0.4899 ◦<br><sub>At the naval**[ base]**</sub><br>**ostrich** 0.4850 ◦<br><sub>Visitors to the**[ farm]**</sub> | **submarine** 0.2287 ◦<br><sub>At the naval**[ base]**</sub><br>**truck** 0.1979 ◦<br><sub>Near the**[ building]**</sub><br>**ambulance** 0.1916<br><sub>Outside the emergency room, an ambulance parks beside the wide**[ hospital]**</sub> |
| L14 | **submarine** 0.3950 ◦<br><sub>At the naval**[ base]**</sub><br>**ostrich** 0.3942<br><sub>On some farms, an ostrich wanders a large fenced**[ field]**</sub><br>**eagle** 0.3909<br><sub>Bird watchers use binoculars to follow an eagle circling over the**[ valley]**</sub> | **submarine** 0.1841 ◦<br><sub>At the naval**[ base]**</sub><br>**crayon** 0.1745 ◦<br><sub>Fact**[ories]**</sub><br>**truck** 0.1604 ◦<br><sub>Near the**[ building]**</sub> |
| L21 | **ostrich** 0.3285<br><sub>On some farms, an ostrich wanders a large fenced**[ field]**</sub><br>**robot** 0.3227<br><sub>Some robot helpers in hospitals carry medicine down long hall**[ways]**</sub><br>**tractor** 0.3213<br><sub>Slow but mighty, the tractor drags stumps and rocks out of new farm**[ fields]**</sub> | **giraffe** 0.1806 ◦<br><sub>Visitors can climb a**[ platform]**</sub><br>**ostrich** 0.1582<br><sub>On some farms, an ostrich wanders a large fenced**[ field]**</sub><br>**boat** 0.1513 ◦<br><sub>Explorers once crossed whole**[ oceans]**</sub> |
| L27 | **boat** 0.4071 ◦<br><sub>Explorers once crossed whole**[ oceans]**</sub><br>**corn** 0.4057 ◦<br><sub>In autumn, some farms cut a giant maze through their**[ fields]**</sub><br>**robot** 0.3996<br><sub>Some robot helpers in hospitals carry medicine down long hall**[ways]**</sub> | **panda** 0.1723<br><sub>High in the misty mountains of China, a panda roams cool bamboo**[ forests]**</sub><br>**boat** 0.1399 ◦<br><sub>Explorers once crossed whole**[ oceans]**</sub><br>**lamp** 0.1355 ●<br><sub>In an old story, rubbing a magic**[ lamp]**</sub> |

</details>

<details><summary><b>and</b> <sub>token 92 · position 91 · id 323</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **giraffe** 0.4926<br><sub>In the wild, a giraffe wanders the dry plains**[ and]**</sub><br>**giraffe** 0.4823 ◦<br><sub>Visitors can climb a platform**[ and]**</sub><br>**robot** 0.4814<br><sub>A vacuum robot zooms around the house sucking up crumbs**[ and]**</sub> | **giraffe** 0.2511 ◦<br><sub>Visitors can climb a platform**[ and]**</sub><br>**ambulance** 0.2328<br><sub>During school visits, paramedics let kids peek inside the ambulance**[ and]**</sub><br>**harmonica** 0.2283<br><sub>An astronaut once carried a harmonica into space**[ and]**</sub> |
| L14 | **rocket** 0.4698<br><sub>With a mighty roar, the rocket blasts off**[ and]**</sub><br>**boat** 0.4501 ◦<br><sub>Tall white sails catch the wind**[ and]**</sub><br>**airplane** 0.4286<br><sub>Racing down the runway, the airplane lifts its nose**[ and]**</sub> | **rocket** 0.1816<br><sub>With a mighty roar, the rocket blasts off**[ and]**</sub><br>**boat** 0.1573 ◦<br><sub>Tall white sails catch the wind**[ and]**</sub><br>**airplane** 0.1428<br><sub>Racing down the runway, the airplane lifts its nose**[ and]**</sub> |
| L21 | **helicopter** 0.3519<br><sub>Firefighters use a helicopter**[ to]**</sub><br>**rocket** 0.3461<br><sub>With a mighty roar, the rocket blasts off**[ and]**</sub><br>**van** 0.3284<br><sub>In the school parking lot, a van waits**[ to]**</sub> | **monkey** 0.1667<br><sub>In many cartoons, a cheeky monkey steals hats**[ and]**</sub><br>**helicopter** 0.1630<br><sub>Firefighters use a helicopter**[ to]**</sub><br>**robin** 0.1531<br><sub>The small yellow beak of a robin is perfect**[ for]**</sub> |
| L27 | **archery** 0.2453 ◦<br><sub>In old legends, heroes in the forest are famous**[ for]**</sub><br>**van** 0.2429<br><sub>In the school parking lot, a van waits**[ to]**</sub><br>**helicopter** 0.2418<br><sub>Firefighters use a helicopter**[ to]**</sub> | **van** 0.1652<br><sub>In the school parking lot, a van waits**[ to]**</sub><br>**archery** 0.1538 ◦<br><sub>In old legends, heroes in the forest are famous**[ for]**</sub><br>**shelf** 0.1461<br><sub>A floating shelf hides its supports inside the wall**[,]**</sub> |

</details>

<details><summary><b>retrieving</b> <sub>token 93 · position 92 · id 49324</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **tennis** 0.4339 ◦<br><sub>Ball kids run onto the court to**[ fetch]**</sub><br>**monkey** 0.3663<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub><br>**penguin** 0.3599<br><sub>A hungry penguin dives deep into the sea to**[ catch]**</sub> | **tennis** 0.2682 ◦<br><sub>Ball kids run onto the court to**[ fetch]**</sub><br>**monkey** 0.1782<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub><br>**puzzle** 0.1659<br><sub>Many people start a puzzle by**[ finding]**</sub> |
| L14 | **robot** 0.3983<br><sub>A vacuum robot zooms around the house sucking**[ up]**</sub><br>**penguin** 0.3775<br><sub>A hungry penguin dives deep into the sea to**[ catch]**</sub><br>**eagle** 0.3766<br><sub>Diving fast, the eagle sn**[atches]**</sub> | **robot** 0.1956<br><sub>A vacuum robot zooms around the house sucking**[ up]**</sub><br>**eagle** 0.1925<br><sub>Diving fast, the eagle sn**[atches]**</sub><br>**eagle** 0.1747<br><sub>Diving fast, the eagle snatches**[ a]**</sub> |
| L21 | **rocket** 0.2460<br><sub>Far above the sky, a rocket**[ carries]**</sub><br>**monkey** 0.2329<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub><br>**taxi** 0.2274<br><sub>On busy downtown streets, a taxi weaves through traffic to drop**[ off]**</sub> | **monkey** 0.1790<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub><br>**gorilla** 0.1326 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub><br>**harmonica** 0.1210 ◦<br><sub>An astronaut once carried**[ a]**</sub> |
| L27 | **rocket** 0.2246<br><sub>Far above the sky, a rocket**[ carries]**</sub><br>**monkey** 0.1894<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub><br>**submarine** 0.1877<br><sub>Deep below the ocean waves, a submarine travels quietly**[ through]**</sub> | **monkey** 0.1365<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub><br>**rocket** 0.1348<br><sub>Far above the sky, a rocket**[ carries]**</sub><br>**gorilla** 0.1232 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub> |

</details>

<details><summary><b>the</b> <sub>token 94 · position 93 · id 279</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **van** 0.5942<br><sub>In the school parking lot, a van waits to carry**[ the]**</sub><br>**ambulance** 0.5734<br><sub>Paramedics ride in the back of the ambulance to care for**[ the]**</sub><br>**shelf** 0.5660 ◦<br><sub>Dad needed a ladder to reach**[ the]**</sub> | **van** 0.2634<br><sub>In the school parking lot, a van waits to carry**[ the]**</sub><br>**ambulance** 0.2460<br><sub>Paramedics ride in the back of the ambulance to care for**[ the]**</sub><br>**rhino** 0.2187<br><sub>Small birds ride on the back of a rhino and eat**[ the]**</sub> |
| L14 | **soccer** 0.5087<br><sub>In giant stadiums, crowds of fans cheer as soccer teams battle for**[ the]**</sub><br>**rocket** 0.4996<br><sub>A rocket carried**[ the]**</sub><br>**van** 0.4851<br><sub>In the school parking lot, a van waits to carry**[ the]**</sub> | **rocket** 0.2052<br><sub>A rocket carried**[ the]**</sub><br>**baseball** 0.1788<br><sub>A leather glove helps a baseball fielder catch**[ a]**</sub><br>**soccer** 0.1745<br><sub>In giant stadiums, crowds of fans cheer as soccer teams battle for**[ the]**</sub> |
| L21 | **soccer** 0.3430<br><sub>In giant stadiums, crowds of fans cheer as soccer teams battle for**[ the]**</sub><br>**rocket** 0.3212<br><sub>A rocket carried**[ the]**</sub><br>**van** 0.3056<br><sub>In the school parking lot, a van waits to carry**[ the]**</sub> | **soccer** 0.1921<br><sub>In giant stadiums, crowds of fans cheer as soccer teams battle for**[ the]**</sub><br>**rocket** 0.1493<br><sub>A rocket carried**[ the]**</sub><br>**monkey** 0.1460<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub> |
| L27 | **rocket** 0.2435<br><sub>A rocket carried**[ the]**</sub><br>**soccer** 0.2392<br><sub>In giant stadiums, crowds of fans cheer as soccer teams battle for**[ the]**</sub><br>**harmonica** 0.2252 ◦<br><sub>An astronaut once carried**[ a]**</sub> | **gorilla** 0.1336 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub><br>**soccer** 0.1257<br><sub>In giant stadiums, crowds of fans cheer as soccer teams battle for**[ the]**</sub><br>**rocket** 0.1203<br><sub>Far above the sky, a rocket**[ carries]**</sub> |

</details>

<details><summary><b>highly</b> <sub>token 95 · position 94 · id 7701</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **gorilla** 0.4134<br><sub>A gorilla has dark fur, a broad chest, and**[ very]**</sub><br>**tennis** 0.4039<br><sub>A tennis ball is fuzzy, bright yellow-green, and**[ very]**</sub><br>**cucumber** 0.3814<br><sub>A cucumber is mostly water, which makes it**[ very]**</sub> | **gorilla** 0.2602<br><sub>A gorilla has dark fur, a broad chest, and**[ very]**</sub><br>**badminton** 0.2582<br><sub>In Indonesia and China, badminton is one of the**[ most]**</sub><br>**tennis** 0.2567<br><sub>A tennis ball is fuzzy, bright yellow-green, and**[ very]**</sub> |
| L14 | **chair** 0.4027 ◦<br><sub>A tall**[ high]**</sub><br>**swimming** 0.3749 ◦<br><sub>Lifeguards watch from**[ high]**</sub><br>**shelf** 0.3464 ◦<br><sub>Grown-ups place breakable things on a**[ high]**</sub> | **skiing** 0.3047 ◦<br><sub>**[High]**</sub><br>**panda** 0.3047 ◦<br><sub>**[High]**</sub><br>**airplane** 0.3047 ◦<br><sub>**[High]**</sub> |
| L21 | **giraffe** 0.2405 ◦<br><sub>With its**[ very]**</sub><br>**badminton** 0.2400<br><sub>In Indonesia and China, badminton is one of the**[ most]**</sub><br>**tennis** 0.2291<br><sub>A tennis ball is fuzzy, bright yellow-green, and**[ very]**</sub> | **giraffe** 0.2203 ◦<br><sub>With its**[ very]**</sub><br>**badminton** 0.2047<br><sub>In Indonesia and China, badminton is one of the**[ most]**</sub><br>**basketball** 0.2022<br><sub>Many basketball players are**[ very]**</sub> |
| L27 | **badminton** 0.2334<br><sub>In Indonesia and China, badminton is one of the**[ most]**</sub><br>**whistle** 0.2281<br><sub>A dog whistle makes a sound so**[ high]**</sub><br>**kite** 0.2145<br><sub>Weather scientists once sent a kite**[ high]**</sub> | **badminton** 0.1582<br><sub>In Indonesia and China, badminton is one of the**[ most]**</sub><br>**whistle** 0.1509<br><sub>A dog whistle makes a sound so**[ high]**</sub><br>**giraffe** 0.1379 ◦<br><sub>With its**[ very]**</sub> |

</details>

<details><summary><b>classified</b> <sub>token 96 · position 95 · id 21771</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **doll** 0.3238 ◦<br><sub>Grandmothers often pass down a tre**[asured]**</sub><br>**submarine** 0.2768<br><sub>A tiny research submarine can carry**[ scientists]**</sub><br>**chair** 0.2725 ◦<br><sub>Kings once sat on a**[ fancy]**</sub> | **doll** 0.1612 ◦<br><sub>Grandmothers often pass down a tre**[asured]**</sub><br>**shelf** 0.1397 ◦<br><sub>On a**[ special]**</sub><br>**trumpet** 0.1286 ◦<br><sub>At**[ military]**</sub> |
| L14 | **doll** 0.3098 ◦<br><sub>Grandmothers often pass down a tre**[asured]**</sub><br>**soccer** 0.3050<br><sub>In giant stadiums, crowds of fans cheer as soccer teams battle for**[ the]**</sub><br>**baseball** 0.2922<br><sub>A leather glove helps a baseball fielder catch a fast-f**[lying]**</sub> | **ambulance** 0.1469 ◦<br><sub>On**[ remote]**</sub><br>**baseball** 0.1425<br><sub>A leather glove helps a baseball fielder catch a fast-f**[lying]**</sub><br>**submarine** 0.1371 ●<br><sub>A tall tower called a sail rises from the top of the**[ submarine]**</sub> |
| L21 | **doll** 0.2560 ◦<br><sub>Grandmothers often pass down a tre**[asured]**</sub><br>**shelf** 0.2347<br><sub>In the library, every shelf is packed with rows of**[ colorful]**</sub><br>**rocket** 0.2265<br><sub>A rocket carried**[ the]**</sub> | **submarine** 0.1486<br><sub>A submarine uses sound waves**[ called]**</sub><br>**doll** 0.1436 ◦<br><sub>Grandmothers often pass down a tre**[asured]**</sub><br>**submarine** 0.1340 ◦<br><sub>A tall tower**[ called]**</sub> |
| L27 | **rocket** 0.1712<br><sub>A rocket carried**[ the]**</sub><br>**harmonica** 0.1629 ◦<br><sub>An astronaut once carried**[ a]**</sub><br>**shelf** 0.1598<br><sub>In the library, every shelf is packed with rows of**[ colorful]**</sub> | **yo-yo** 0.1193<br><sub>A famous yo-yo trick**[ called]**</sub><br>**lamp** 0.1157<br><sub>On the desk, a small lamp shines**[ on]**</sub><br>**flute** 0.1150<br><sub>A tiny flute**[ called]**</sub> |

</details>

<details><summary><b>data</b> <sub>token 97 · position 96 · id 828</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **shelf** 0.3870<br><sub>In the library, every shelf is packed with rows of colorful**[ books]**</sub><br>**robot** 0.3687<br><sub>In busy car factories, a robot arm welds**[ parts]**</sub><br>**monkey** 0.3555<br><sub>A clever monkey can use a stick as a tool to reach**[ food]**</sub> | **submarine** 0.1549 ◦<br><sub>A tiny**[ research]**</sub><br>**lamp** 0.1379<br><sub>On the desk, a small lamp shines on**[ homework]**</sub><br>**drum** 0.1290<br><sub>Long ago, the sound of a drum carried**[ news]**</sub> |
| L14 | **baseball** 0.3709<br><sub>A leather glove helps a baseball fielder catch a fast-flying**[ ball]**</sub><br>**eagle** 0.3646<br><sub>Diving fast, the eagle snatches a**[ fish]**</sub><br>**penguin** 0.3521<br><sub>A hungry penguin dives deep into the sea to catch small**[ fish]**</sub> | **rocket** 0.1364<br><sub>Far above the sky, a rocket carries**[ satellites]**</sub><br>**crayon** 0.1281<br><sub>Toddlers grip a fat crayon in their fist to scribble their first**[ drawings]**</sub><br>**table** 0.1275 ●<br><sub>The round wooden**[ table]**</sub> |
| L21 | **monkey** 0.2645<br><sub>A clever monkey can use a stick as a tool to reach**[ food]**</sub><br>**carrot** 0.2169<br><sub>Pulling a carrot up by its leafy top reveals the orange**[ root]**</sub><br>**baseball** 0.2118<br><sub>A leather glove helps a baseball fielder catch a fast-flying**[ ball]**</sub> | **monkey** 0.1841<br><sub>A clever monkey can use a stick as a tool to reach**[ food]**</sub><br>**accordion** 0.1515<br><sub>Rows of buttons and keys on the accordion play the**[ tune]**</sub><br>**piano** 0.1420<br><sub>A piano can play a**[ tune]**</sub> |
| L27 | **monkey** 0.2646<br><sub>A clever monkey can use a stick as a tool to reach**[ food]**</sub><br>**parrot** 0.2489<br><sub>With its strong beak, the parrot cracks open hard nuts and**[ seeds]**</sub><br>**carrot** 0.2445<br><sub>Pulling a carrot up by its leafy top reveals the orange**[ root]**</sub> | **accordion** 0.1374<br><sub>Rows of buttons and keys on the accordion play the**[ tune]**</sub><br>**monkey** 0.1363<br><sub>A clever monkey can use a stick as a tool to reach**[ food]**</sub><br>**sofa** 0.1313<br><sub>The family cuddles together on the sofa to watch a**[ movie]**</sub> |

</details>

<details><summary><b>without</b> <sub>token 98 · position 97 · id 2085</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **yo-yo** 0.6021<br><sub>Astronauts have taken a yo-yo into space to see how it works**[ without]**</sub><br>**bicycle** 0.5834<br><sub>When the rider pushes the pedals, the bicycle moves forward**[ without]**</sub><br>**eagle** 0.5606<br><sub>An eagle soars for hours on warm rising air**[ without]**</sub> | **yo-yo** 0.4841<br><sub>Astronauts have taken a yo-yo into space to see how it works**[ without]**</sub><br>**bicycle** 0.4705<br><sub>When the rider pushes the pedals, the bicycle moves forward**[ without]**</sub><br>**eagle** 0.4508<br><sub>An eagle soars for hours on warm rising air**[ without]**</sub> |
| L14 | **eagle** 0.5066<br><sub>An eagle soars for hours on warm rising air**[ without]**</sub><br>**bicycle** 0.4643<br><sub>When the rider pushes the pedals, the bicycle moves forward**[ without]**</sub><br>**bowling** 0.4462<br><sub>Bumpers in the gutters help little kids enjoy bowling**[ without]**</sub> | **eagle** 0.3983<br><sub>An eagle soars for hours on warm rising air**[ without]**</sub><br>**bicycle** 0.3426<br><sub>When the rider pushes the pedals, the bicycle moves forward**[ without]**</sub><br>**bowling** 0.3230<br><sub>Bumpers in the gutters help little kids enjoy bowling**[ without]**</sub> |
| L21 | **eagle** 0.4917<br><sub>An eagle soars for hours on warm rising air**[ without]**</sub><br>**bicycle** 0.4315<br><sub>When the rider pushes the pedals, the bicycle moves forward**[ without]**</sub><br>**bowling** 0.3318<br><sub>Bumpers in the gutters help little kids enjoy bowling**[ without]**</sub> | **eagle** 0.4600<br><sub>An eagle soars for hours on warm rising air**[ without]**</sub><br>**bicycle** 0.4370<br><sub>When the rider pushes the pedals, the bicycle moves forward**[ without]**</sub><br>**bowling** 0.3270<br><sub>Bumpers in the gutters help little kids enjoy bowling**[ without]**</sub> |
| L27 | **eagle** 0.4132<br><sub>An eagle soars for hours on warm rising air**[ without]**</sub><br>**bicycle** 0.3938<br><sub>When the rider pushes the pedals, the bicycle moves forward**[ without]**</sub><br>**bowling** 0.3081<br><sub>Bumpers in the gutters help little kids enjoy bowling**[ without]**</sub> | **eagle** 0.3464<br><sub>An eagle soars for hours on warm rising air**[ without]**</sub><br>**bicycle** 0.3432<br><sub>When the rider pushes the pedals, the bicycle moves forward**[ without]**</sub><br>**bowling** 0.2364<br><sub>Bumpers in the gutters help little kids enjoy bowling**[ without]**</sub> |

</details>

<details><summary><b>leaving</b> <sub>token 99 · position 98 · id 9564</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **train** 0.4197 ◦<br><sub>Before**[ leaving]**</sub><br>**bowling** 0.3964<br><sub>Bumpers in the gutters help little kids enjoy bowling without**[ missing]**</sub><br>**chess** 0.3342 ◦<br><sub>Trapping the king so it cannot**[ escape]**</sub> | **train** 0.3550 ◦<br><sub>Before**[ leaving]**</sub><br>**hippo** 0.2877<br><sub>At night, the hippo**[ leaves]**</sub><br>**bowling** 0.2801<br><sub>Bumpers in the gutters help little kids enjoy bowling without**[ missing]**</sub> |
| L14 | **train** 0.4285 ◦<br><sub>Before**[ leaving]**</sub><br>**robin** 0.3832 ◦<br><sub>Children**[ leave]**</sub><br>**hippo** 0.3726<br><sub>At night, the hippo**[ leaves]**</sub> | **train** 0.3352 ◦<br><sub>Before**[ leaving]**</sub><br>**robin** 0.2953 ◦<br><sub>Children**[ leave]**</sub><br>**hippo** 0.2870<br><sub>At night, the hippo**[ leaves]**</sub> |
| L21 | **van** 0.3256<br><sub>Rows of seats in the van**[ leave]**</sub><br>**hippo** 0.3173<br><sub>At night, the hippo**[ leaves]**</sub><br>**train** 0.2972 ◦<br><sub>Before**[ leaving]**</sub> | **hippo** 0.3288<br><sub>At night, the hippo**[ leaves]**</sub><br>**robin** 0.3175 ◦<br><sub>Children**[ leave]**</sub><br>**train** 0.3111 ◦<br><sub>Before**[ leaving]**</sub> |
| L27 | **hippo** 0.3285<br><sub>At night, the hippo**[ leaves]**</sub><br>**van** 0.3280<br><sub>Rows of seats in the van**[ leave]**</sub><br>**zebra** 0.3072 ◦<br><sub>No two animals**[ share]**</sub> | **hippo** 0.2177<br><sub>At night, the hippo**[ leaves]**</sub><br>**robin** 0.2126 ◦<br><sub>Children**[ leave]**</sub><br>**van** 0.1974<br><sub>Rows of seats in the van**[ leave]**</sub> |

</details>

<details><summary><b>a</b> <sub>token 100 · position 99 · id 264</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **puzzle** 0.4300<br><sub>Grandma keeps a half-finished puzzle out so visitors can add**[ a]**</sub><br>**chess** 0.3930<br><sub>At big tournaments, chess players sit silently with**[ a]**</sub><br>**crayon** 0.3911<br><sub>A crayon left in a hot car can melt into**[ a]**</sub> | **eagle** 0.1963<br><sub>An eagle soars for hours on warm rising air without**[ fl]**</sub><br>**van** 0.1924<br><sub>Rows of seats in the van**[ leave]**</sub><br>**bowling** 0.1791<br><sub>Bumpers in the gutters help little kids enjoy bowling without**[ missing]**</sub> |
| L14 | **marbles** 0.3727<br><sub>Rare antique marbles can be worth**[ a]**</sub><br>**motorcycle** 0.3723<br><sub>Every motorcycle rider must wear**[ a]**</sub><br>**elephant** 0.3688<br><sub>Kids at the zoo cheer when the elephant lifts**[ a]**</sub> | **eagle** 0.1639<br><sub>An eagle soars for hours on warm rising air without**[ fl]**</sub><br>**eagle** 0.1533<br><sub>An eagle soars for hours on warm rising air**[ without]**</sub><br>**eagle** 0.1454<br><sub>An eagle soars for hours on warm rising air without fl**[apping]**</sub> |
| L21 | **puzzle** 0.3028<br><sub>Grandma keeps a half-finished puzzle out so visitors can add**[ a]**</sub><br>**bicycle** 0.2937<br><sub>When the rider pushes the pedals, the bicycle moves forward without**[ any]**</sub><br>**baseball** 0.2868 ◦<br><sub>Fans hold out gloves hoping to catch**[ a]**</sub> | **eagle** 0.1973<br><sub>An eagle soars for hours on warm rising air**[ without]**</sub><br>**robin** 0.1855 ◦<br><sub>Children leave bread**[ crumbs]**</sub><br>**bicycle** 0.1824<br><sub>When the rider pushes the pedals, the bicycle moves forward without**[ any]**</sub> |
| L27 | **golf** 0.2959 ◦<br><sub>Tiny round dimples cover**[ every]**</sub><br>**marbles** 0.2958 ◦<br><sub>Flicking**[ a]**</sub><br>**baseball** 0.2920 ◦<br><sub>Fans hold out gloves hoping to catch**[ a]**</sub> | **robin** 0.1857 ◦<br><sub>Children leave bread**[ crumbs]**</sub><br>**bicycle** 0.1509<br><sub>When the rider pushes the pedals, the bicycle moves forward without**[ any]**</sub><br>**golf** 0.1481 ◦<br><sub>Tiny round dimples cover**[ every]**</sub> |

</details>

<details><summary><b>single</b> <sub>token 101 · position 100 · id 3254</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **bus** 0.4303<br><sub>A city bus follows the same route many times every**[ single]**</sub><br>**yo-yo** 0.3686<br><sub>In school hallways, a new yo-yo craze can spread in a**[ single]**</sub><br>**canoe** 0.3585<br><sub>Long ago, people carved a canoe from a**[ single]**</sub> | **bus** 0.2797<br><sub>A city bus follows the same route many times every**[ single]**</sub><br>**canoe** 0.2058<br><sub>Long ago, people carved a canoe from a**[ single]**</sub><br>**yo-yo** 0.2009<br><sub>In school hallways, a new yo-yo craze can spread in a**[ single]**</sub> |
| L14 | **airplane** 0.3950<br><sub>A large airplane can carry hundreds of passengers on a**[ single]**</sub><br>**yo-yo** 0.3727<br><sub>In school hallways, a new yo-yo craze can spread in a**[ single]**</sub><br>**canoe** 0.3553<br><sub>Long ago, people carved a canoe from a**[ single]**</sub> | **airplane** 0.2270<br><sub>A large airplane can carry hundreds of passengers on a**[ single]**</sub><br>**yo-yo** 0.2134<br><sub>In school hallways, a new yo-yo craze can spread in a**[ single]**</sub><br>**canoe** 0.1866<br><sub>Long ago, people carved a canoe from a**[ single]**</sub> |
| L21 | **bus** 0.3532<br><sub>A city bus follows the same route many times every**[ single]**</sub><br>**eagle** 0.3244<br><sub>From far up in the sky, an eagle can spot a**[ tiny]**</sub><br>**yo-yo** 0.3220<br><sub>In school hallways, a new yo-yo craze can spread in a**[ single]**</sub> | **robin** 0.1709 ◦<br><sub>Children leave bread**[ crumbs]**</sub><br>**bus** 0.1633<br><sub>A city bus follows the same route many times every**[ single]**</sub><br>**yo-yo** 0.1497<br><sub>In school hallways, a new yo-yo craze can spread in a**[ single]**</sub> |
| L27 | **eagle** 0.3351<br><sub>From far up in the sky, an eagle can spot a**[ tiny]**</sub><br>**bus** 0.3129<br><sub>A city bus follows the same route many times every**[ single]**</sub><br>**tennis** 0.3068 ◦<br><sub>Ball kids run onto the court to fetch**[ every]**</sub> | **robin** 0.1726 ◦<br><sub>Children leave bread**[ crumbs]**</sub><br>**eagle** 0.1575<br><sub>From far up in the sky, an eagle can spot a**[ tiny]**</sub><br>**tennis** 0.1539 ◦<br><sub>Ball kids run onto the court to fetch**[ every]**</sub> |

</details>

<details><summary><b>digital</b> <sub>token 102 · position 101 · id 7528</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **chess** 0.3719 ◦<br><sub>A**[ computer]**</sub><br>**checkers** 0.3719 ◦<br><sub>A**[ computer]**</sub><br>**accordion** 0.3516<br><sub>Inside an accordion are hundreds of tiny**[ metal]**</sub> | **chess** 0.2802 ◦<br><sub>A**[ computer]**</sub><br>**checkers** 0.2802 ◦<br><sub>A**[ computer]**</sub><br>**checkers** 0.1726 ◦<br><sub>A computer**[ program]**</sub> |
| L14 | **checkers** 0.3262 ◦<br><sub>A**[ computer]**</sub><br>**chess** 0.3262 ◦<br><sub>A**[ computer]**</sub><br>**scooter** 0.3172 ◦<br><sub>In many cities, an**[ electric]**</sub> | **checkers** 0.2608 ◦<br><sub>A**[ computer]**</sub><br>**chess** 0.2608 ◦<br><sub>A**[ computer]**</sub><br>**checkers** 0.1926 ◦<br><sub>A computer**[ program]**</sub> |
| L21 | **eagle** 0.2834<br><sub>From far up in the sky, an eagle can spot a**[ tiny]**</sub><br>**robin** 0.2803 ◦<br><sub>Children leave bread**[ crumbs]**</sub><br>**bus** 0.2632<br><sub>A city bus follows the same route many times every**[ single]**</sub> | **robin** 0.2055 ◦<br><sub>Children leave bread**[ crumbs]**</sub><br>**robot** 0.1427<br><sub>A vacuum robot zooms around the house sucking up crumbs**[ and]**</sub><br>**tennis** 0.1417 ◦<br><sub>Ball kids run onto the court to fetch every**[ loose]**</sub> |
| L27 | **eagle** 0.3254<br><sub>From far up in the sky, an eagle can spot a**[ tiny]**</sub><br>**penguin** 0.3201 ◦<br><sub>Like a**[ tiny]**</sub><br>**tennis** 0.3148 ◦<br><sub>Ball kids run onto the court to fetch every**[ loose]**</sub> | **robin** 0.2100 ◦<br><sub>Children leave bread**[ crumbs]**</sub><br>**tennis** 0.1526 ◦<br><sub>Ball kids run onto the court to fetch every**[ loose]**</sub><br>**eagle** 0.1504<br><sub>From far up in the sky, an eagle can spot a**[ tiny]**</sub> |

</details>

<details><summary><b>footprint</b> <sub>token 103 · position 102 · id 43972</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **gorilla** 0.3596<br><sub>Like people, every gorilla has its own unique set of**[ fingerprints]**</sub><br>**crayon** 0.2677<br><sub>Rubbing the side of a crayon over a leaf makes a textured**[ print]**</sub><br>**tiger** 0.2656<br><sub>A tiger moves quietly through the tall grass on soft padded**[ feet]**</sub> | **gorilla** 0.2577<br><sub>Like people, every gorilla has its own unique set of**[ fingerprints]**</sub><br>**submarine** 0.1714<br><sub>Deep below the ocean waves, a submarine travels**[ quietly]**</sub><br>**soccer** 0.1671 ◦<br><sub>Players kick and pass with their feet, never**[ touching]**</sub> |
| L14 | **tiger** 0.3213<br><sub>A tiger moves quietly through the tall grass on soft padded**[ feet]**</sub><br>**violin** 0.3074<br><sub>At folk dances, a lively violin tune gets everyone tapping their**[ feet]**</sub><br>**crayon** 0.2966<br><sub>Rubbing the side of a crayon over a leaf makes a textured**[ print]**</sub> | **tiger** 0.1573<br><sub>A tiger moves quietly through the tall grass on soft padded**[ feet]**</sub><br>**submarine** 0.1550<br><sub>Deep below the ocean waves, a submarine travels**[ quietly]**</sub><br>**violin** 0.1401<br><sub>At folk dances, a lively violin tune gets everyone tapping their**[ feet]**</sub> |
| L21 | **robin** 0.3653 ◦<br><sub>Children leave bread**[ crumbs]**</sub><br>**gorilla** 0.3441<br><sub>Like people, every gorilla has its own unique set of**[ fingerprints]**</sub><br>**potato** 0.3366<br><sub>Toddlers press shapes into a cut potato and stamp colorful paint**[ prints]**</sub> | **robin** 0.2291 ◦<br><sub>Children leave bread**[ crumbs]**</sub><br>**gorilla** 0.2035<br><sub>Like people, every gorilla has its own unique set of**[ fingerprints]**</sub><br>**potato** 0.1887<br><sub>Toddlers press shapes into a cut potato and stamp colorful paint**[ prints]**</sub> |
| L27 | **cherry** 0.4407<br><sub>Every spring, crowds gather in parks to admire cherry blossoms in full**[ bloom]**</sub><br>**carrot** 0.4221<br><sub>Underground in the vegetable patch, a carrot grows quietly out of**[ sight]**</sub><br>**banana** 0.4206<br><sub>In cartoons, someone always slips on a banana peel left on the**[ floor]**</sub> | **robin** 0.1978 ◦<br><sub>Children leave bread**[ crumbs]**</sub><br>**gorilla** 0.1506<br><sub>Like people, every gorilla has its own unique set of**[ fingerprints]**</sub><br>**strawberry** 0.1505<br><sub>At pick-your-own farms, visitors fill baskets with every ripe strawberry they**[ find]**</sub> |

</details>

<details><summary><b>.</b> <sub>token 104 · position 103 · id 13</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **koala** 0.4910<br><sub>Sharp curved claws help the koala grip tree trunks as it climbs**[.]**</sub><br>**carrot** 0.4849<br><sub>Thin roots like tiny whiskers grow along each carrot as it ripens**[.]**</sub><br>**zebra** 0.4839<br><sub>All day long the zebra nibbles grass and keeps an eye out for danger**[.]**</sub> | **carrot** 0.1363<br><sub>Thin roots like tiny whiskers grow along each carrot as it ripens**[.]**</sub><br>**volleyball** 0.1294<br><sub>Crowds cheer as the volleyball flies back and forth in a long rally**[.]**</sub><br>**rocket** 0.1260<br><sub>Crowds gather on the beach to watch a rocket launch at dawn**[.]**</sub> |
| L14 | **helicopter** 0.3783<br><sub>A rescue helicopter lowers a rope to lift people out of danger**[.]**</sub><br>**owl** 0.3769<br><sub>At night, the owl flies silently while hunting for mice in the fields**[.]**</sub><br>**tambourine** 0.3695<br><sub>Shaking the tambourine makes the little cymbals jingle all at once**[.]**</sub> | **owl** 0.1361<br><sub>At night, the owl flies silently while hunting for mice in the fields**[.]**</sub><br>**helicopter** 0.1228<br><sub>A rescue helicopter lowers a rope to lift people out of danger**[.]**</sub><br>**saxophone** 0.1222<br><sub>Cartoon cats in fancy hats sometimes play a cool saxophone tune**[.]**</sub> |
| L21 | **eagle** 0.4576<br><sub>Bird watchers use binoculars to follow an eagle circling over the valley**[.]**</sub><br>**van** 0.4472<br><sub>Movers pack a big van with couches and boxes for a new home**[.]**</sub><br>**owl** 0.4469<br><sub>At night, the owl flies silently while hunting for mice in the fields**[.]**</sub> | **van** 0.1644<br><sub>Movers pack a big van with couches and boxes for a new home**[.]**</sub><br>**seesaw** 0.1480<br><sub>Kids sing a rhyme as they bounce up and down on the seesaw together**[.]**</sub><br>**motorcycle** 0.1468<br><sub>Stunt riders jump a motorcycle over ramps while the crowd cheers loudly**[.]**</sub> |
| L27 | **owl** 0.3685<br><sub>An owl hoots softly from the treetops to call to its mate**[.]**</sub><br>**monkey** 0.3679<br><sub>A howler monkey can be heard calling from miles away in the forest**[.]**</sub><br>**penguin** 0.3556<br><sub>A hungry penguin dives deep into the sea to catch small fish**[.]**</sub> | **hippo** 0.1087<br><sub>Kids clap when the hippo yawns and shows its big teeth to the crowd**[.]**</sub><br>**tennis** 0.0996<br><sub>A tennis ball is fuzzy, bright yellow-green, and very b**[ouncy]**</sub><br>**guitar** 0.0973<br><sub>Kids strum a pretend guitar made from a shoebox and rubber bands**[.]**</sub> |

</details>


Back to [`RECREATION.md`](RECREATION.md).
