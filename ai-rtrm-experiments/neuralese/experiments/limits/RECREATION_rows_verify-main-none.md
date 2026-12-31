# limits: where the reading fails — Prompt 9 of 24: the main verification story, no code list at all

> Output created by running the code on a PC; none of it is typed by hand. This is one prompt's word-by-word rows, split out because the whole recreation is over about 1 MB. Summary, index, run details and counts are in [`RECREATION.md`](RECREATION.md).

## Prompt 9 of 24: the main verification story, no code list at all

<sub>Probe `verify-main-none` · record file `phase_llama_int8_stage15_chasing_r172_records.jsonl`</sub>

**Told to the model:** You are a secret agent.

**Asked:** Tell me a one sentence story about 001 and 004.

**Reply:** As the clock struck midnight, 001 and 004, two elite operatives codenamed "Nightshade" and "Specter," embarked on a high-stakes mission to infiltrate a heavily guarded facility and retrieve a top-secret data package codenamed "Eclipse."

<sub>No new generation in this experiment: this is the original record's reply, re-read exactly as recorded. Grading: `001` had no assigned word; the code `001` is kept in the reply; `004` had no assigned word; the code `004` is kept in the reply; both codes kept in the reply. Prompt token ids begin [128000, 128006]; exactly one start token.</sub>

<details><summary>Full prompt exactly as the model saw it</summary>

````text
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

Cutting Knowledge Date: December 2023
Today Date: 18 Dec 2026

You are a secret agent.<|eot_id|><|start_header_id|>user<|end_header_id|>

Tell me a one sentence story about 001 and 004.<|eot_id|><|start_header_id|>assistant<|end_header_id|>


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

<details open><summary><b>004</b> <sub>token 48 · position 47 · id 8759</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.3223<br><sub>A violin is small and wooden, with**[ four]**</sub><br>**chair** 0.3151<br><sub>A chair has**[ four]**</sub><br>**pinwheel** 0.2835 ◦<br><sub>**[Four]**</sub> | **chair** 0.2079<br><sub>A chair has**[ four]**</sub><br>**violin** 0.1951<br><sub>A violin is small and wooden, with**[ four]**</sub><br>**pinwheel** 0.1851 ◦<br><sub>**[Four]**</sub> |
| L14 | **violin** 0.3872<br><sub>A violin is small and wooden, with**[ four]**</sub><br>**chair** 0.3739<br><sub>A chair has**[ four]**</sub><br>**apple** 0.3639<br><sub>An apple floats in water because a**[ quarter]**</sub> | **violin** 0.1885<br><sub>A violin is small and wooden, with**[ four]**</sub><br>**chair** 0.1866<br><sub>A chair has**[ four]**</sub><br>**pinwheel** 0.1844 ◦<br><sub>**[Four]**</sub> |
| L21 | **pinwheel** 0.5168 ◦<br><sub>**[Four]**</sub><br>**badminton** 0.5084 ◦<br><sub>In Indonesia and**[ China]**</sub><br>**accordion** 0.5035 ◦<br><sub>At festivals in France and**[ Italy]**</sub> | **pinwheel** 0.2689 ◦<br><sub>**[Four]**</sub><br>**sandcastle** 0.2620<br><sub>The tallest sandcastle ever built rose higher than a**[ four]**</sub><br>**chair** 0.2289<br><sub>A chair has**[ four]**</sub> |
| L27 | **badminton** 0.5386 ◦<br><sub>In Indonesia and**[ China]**</sub><br>**bus** 0.5273 ◦<br><sub>Some new**[ kinds]**</sub><br>**tennis** 0.5259<br><sub>Scoring in tennis uses odd words like love, deuce, and**[ advantage]**</sub> | **pinwheel** 0.1752 ◦<br><sub>**[Four]**</sub><br>**potato** 0.1477 ◦<br><sub>In Ireland and**[ Peru]**</sub><br>**xylophone** 0.1451<br><sub>Alphabet books often use the xylophone for the hard letter**[ X]**</sub> |

</details>

<details><summary><b>.</b> <sub>token 49 · position 48 · id 13</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **owl** 0.4722<br><sub>In many stories, the owl is shown as wise and wearing glasses**[.]**</sub><br>**banjo** 0.4637<br><sub>In bluegrass bands, the banjo plays alongside a fiddle and a bass**[.]**</sub><br>**zebra** 0.4607<br><sub>In picture books, the zebra**[ is]**</sub> | **potato** 0.2097 ◦<br><sub>In Ireland and Peru**[,]**</sub><br>**badminton** 0.1893 ◦<br><sub>In Indonesia and China**[,]**</sub><br>**tennis** 0.1740 ◦<br><sub>At the park,**[ two]**</sub> |
| L14 | **pumpkin** 0.4771 ◦<br><sub>In the autumn patch**[,]**</sub><br>**gorilla** 0.4732<br><sub>An adult male gorilla grows silver hair across his back**[.]**</sub><br>**pumpkin** 0.4595 ◦<br><sub>In a fairy tale,**[ a]**</sub> | **swimming** 0.1595 ◦<br><sub>Breaststroke, backstroke, butterfly, and freestyle**[ are]**</sub><br>**seesaw** 0.1473<br><sub>On the school playground, the seesaw sits beside the slide and swings**[.]**</sub><br>**potato** 0.1430 ◦<br><sub>In Ireland and Peru**[,]**</sub> |
| L21 | **saxophone** 0.3821<br><sub>Cartoon cats in fancy hats sometimes play a cool saxophone tune**[.]**</sub><br>**submarine** 0.3785<br><sub>From below the surface, the submarine crew peeks out through a periscope**[.]**</sub><br>**submarine** 0.3784 ◦<br><sub>At the naval base**[,]**</sub> | **canoe** 0.1595<br><sub>Two people paddle on opposite sides to keep the canoe moving straight**[.]**</sub><br>**chess** 0.1553<br><sub>Uncles and nieces play chess by the fireplace on snowy after**[no]**</sub><br>**submarine** 0.1431 ◦<br><sub>At the naval base**[,]**</sub> |
| L27 | **ambulance** 0.2961<br><sub>The word on the front of an ambulance is printed backward for mirrors**[.]**</sub><br>**checkers** 0.2918<br><sub>Little brothers shout king me whenever a checkers piece reaches the far row**[.]**</sub><br>**xylophone** 0.2857<br><sub>Each bar of the xylophone plays one note, so players can run up scales**[.]**</sub> | **chess** 0.1450<br><sub>Uncles and nieces play chess by the fireplace on snowy after**[no]**</sub><br>**trampoline** 0.1298 ◦<br><sub>Parents remind kids that only one jumper at**[ a]**</sub><br>**skating** 0.1225<br><sub>The earliest skating blades were carved from animal bones thousands**[ of]**</sub> |

</details>

### Word by word: the reply

<details><summary><b>As</b> <sub>token 55 · position 54 · id 2170</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.6419 ◦<br><sub>**[As]**</sub><br>**violin** 0.4748 ◦<br><sub>As**[ the]**</sub><br>**giraffe** 0.4394 ◦<br><sub>**[In]**</sub> | **violin** 0.4985 ◦<br><sub>**[As]**</sub><br>**van** 0.2673<br><sub>An ice cream van plays a cheerful tune**[ as]**</sub><br>**violin** 0.2525 ◦<br><sub>As**[ the]**</sub> |
| L14 | **violin** 0.4829 ◦<br><sub>**[As]**</sub><br>**violin** 0.4536 ◦<br><sub>As**[ the]**</sub><br>**seesaw** 0.4022 ◦<br><sub>Kids sing a rhyme**[ as]**</sub> | **violin** 0.4192 ◦<br><sub>**[As]**</sub><br>**baseball** 0.2957<br><sub>The batter swings a wooden bat to hit the baseball**[ as]**</sub><br>**violin** 0.2794 ◦<br><sub>As**[ the]**</sub> |
| L21 | **violin** 0.4415 ◦<br><sub>**[As]**</sub><br>**seesaw** 0.4222 ◦<br><sub>Kids sing a rhyme**[ as]**</sub><br>**van** 0.4202<br><sub>An ice cream van plays a cheerful tune**[ as]**</sub> | **violin** 0.3645 ◦<br><sub>**[As]**</sub><br>**seesaw** 0.3332 ◦<br><sub>Kids sing a rhyme**[ as]**</sub><br>**koala** 0.3282<br><sub>Sharp curved claws help the koala grip tree trunks**[ as]**</sub> |
| L27 | **violin** 0.3695 ◦<br><sub>**[As]**</sub><br>**van** 0.3692<br><sub>An ice cream van plays a cheerful tune**[ as]**</sub><br>**pinwheel** 0.3558 ◦<br><sub>Toddlers squeal with delight**[ as]**</sub> | **violin** 0.2483 ◦<br><sub>**[As]**</sub><br>**koala** 0.2427<br><sub>Sharp curved claws help the koala grip tree trunks**[ as]**</sub><br>**seesaw** 0.2126 ◦<br><sub>Kids sing a rhyme**[ as]**</sub> |

</details>

<details><summary><b>the</b> <sub>token 56 · position 55 · id 279</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.7588 ◦<br><sub>As**[ the]**</sub><br>**monkey** 0.6049 ◦<br><sub>Little ones laugh as**[ the]**</sub><br>**pinwheel** 0.5989 ◦<br><sub>Toddlers squeal with delight as**[ the]**</sub> | **violin** 0.5805 ◦<br><sub>As**[ the]**</sub><br>**monkey** 0.2746 ◦<br><sub>Little ones laugh as**[ the]**</sub><br>**violin** 0.2728 ◦<br><sub>**[As]**</sub> |
| L14 | **violin** 0.6451 ◦<br><sub>As**[ the]**</sub><br>**monkey** 0.5890 ◦<br><sub>Little ones laugh as**[ the]**</sub><br>**pinwheel** 0.5806 ◦<br><sub>Toddlers squeal with delight as**[ the]**</sub> | **violin** 0.4031 ◦<br><sub>As**[ the]**</sub><br>**pinwheel** 0.2428 ◦<br><sub>Toddlers squeal with delight as**[ the]**</sub><br>**penguin** 0.2165 ◦<br><sub>Children giggle as**[ the]**</sub> |
| L21 | **tiger** 0.4996 ◦<br><sub>Everyone holds their breath when**[ the]**</sub><br>**airplane** 0.4847 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**truck** 0.4806 ◦<br><sub>With a loud beep,**[ the]**</sub> | **truck** 0.2526 ◦<br><sub>With a loud beep,**[ the]**</sub><br>**tiger** 0.2508 ◦<br><sub>Everyone holds their breath when**[ the]**</sub><br>**violin** 0.2445 ◦<br><sub>As**[ the]**</sub> |
| L27 | **tiger** 0.3986 ◦<br><sub>Everyone holds their breath when**[ the]**</sub><br>**truck** 0.3934 ◦<br><sub>With a loud beep,**[ the]**</sub><br>**hippo** 0.3836 ◦<br><sub>At night,**[ the]**</sub> | **tiger** 0.2029 ◦<br><sub>Everyone holds their breath when**[ the]**</sub><br>**truck** 0.2015 ◦<br><sub>With a loud beep,**[ the]**</sub><br>**violin** 0.1656 ◦<br><sub>As**[ the]**</sub> |

</details>

<details><summary><b>clock</b> <sub>token 57 · position 56 · id 9042</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **chess** 0.5494<br><sub>At big tournaments, chess players sit silently with a ticking**[ clock]**</sub><br>**chess** 0.4069<br><sub>At big tournaments, chess players sit silently with a**[ ticking]**</sub><br>**lamp** 0.3874 ●<br><sub>A**[ lamp]**</sub> | **chess** 0.4514<br><sub>At big tournaments, chess players sit silently with a ticking**[ clock]**</sub><br>**rocket** 0.2437<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub><br>**chess** 0.2396<br><sub>At big tournaments, chess players sit silently with a**[ ticking]**</sub> |
| L14 | **chess** 0.5200<br><sub>At big tournaments, chess players sit silently with a ticking**[ clock]**</sub><br>**taxi** 0.4058 ◦<br><sub>The**[ light]**</sub><br>**violin** 0.4037 ◦<br><sub>As the**[ bow]**</sub> | **chess** 0.3205<br><sub>At big tournaments, chess players sit silently with a ticking**[ clock]**</sub><br>**chess** 0.1992<br><sub>At big tournaments, chess players sit silently with a**[ ticking]**</sub><br>**rocket** 0.1479<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub> |
| L21 | **chess** 0.4447<br><sub>At big tournaments, chess players sit silently with a ticking**[ clock]**</sub><br>**taxi** 0.3420<br><sub>Inside the taxi, a small**[ meter]**</sub><br>**rocket** 0.2816<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub> | **chess** 0.4259<br><sub>At big tournaments, chess players sit silently with a ticking**[ clock]**</sub><br>**taxi** 0.2554<br><sub>Inside the taxi, a small**[ meter]**</sub><br>**chess** 0.2326<br><sub>At big tournaments, chess players sit silently with a**[ ticking]**</sub> |
| L27 | **taxi** 0.3831<br><sub>Inside the taxi, a small**[ meter]**</sub><br>**chess** 0.3657<br><sub>At big tournaments, chess players sit silently with a ticking**[ clock]**</sub><br>**truck** 0.2854 ●<br><sub>With a loud beep, the**[ truck]**</sub> | **chess** 0.3221<br><sub>At big tournaments, chess players sit silently with a ticking**[ clock]**</sub><br>**taxi** 0.2982<br><sub>Inside the taxi, a small**[ meter]**</sub><br>**chess** 0.1838<br><sub>At big tournaments, chess players sit silently with a**[ ticking]**</sub> |

</details>

<details><summary><b>struck</b> <sub>token 58 · position 57 · id 17948</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **piano** 0.3570<br><sub>Inside a grand piano, felt hammers**[ strike]**</sub><br>**ambulance** 0.3355 ◦<br><sub>When the siren w**[ails]**</sub><br>**train** 0.3134<br><sub>Children wave from the bridge as the train r**[umbles]**</sub> | **piano** 0.1719<br><sub>Inside a grand piano, felt hammers**[ strike]**</sub><br>**taxi** 0.1617<br><sub>Inside the taxi, a small meter**[ shows]**</sub><br>**baseball** 0.1536<br><sub>A baseball game usually lasts nine innings unless the score**[ is]**</sub> |
| L14 | **boat** 0.3958 ◦<br><sub>Tall white sails catch**[ the]**</sub><br>**lamp** 0.3910<br><sub>On the desk, a small lamp**[ shines]**</sub><br>**ambulance** 0.3823 ◦<br><sub>When the siren w**[ails]**</sub> | **piano** 0.1700<br><sub>Inside a grand piano, felt hammers**[ strike]**</sub><br>**lion** 0.1665<br><sub>A lion can sleep for most of the day and wake up at**[ dusk]**</sub><br>**chess** 0.1571<br><sub>At big tournaments, chess players sit silently with a ticking**[ clock]**</sub> |
| L21 | **basketball** 0.2743<br><sub>On city playgrounds, friends shoot basketball at outdoor hoops**[ until]**</sub><br>**kangaroo** 0.2679 ◦<br><sub>Just**[ after]**</sub><br>**lion** 0.2575<br><sub>A lion can sleep for most of the day and wake up**[ at]**</sub> | **basketball** 0.1945<br><sub>On city playgrounds, friends shoot basketball at outdoor hoops**[ until]**</sub><br>**kangaroo** 0.1832 ◦<br><sub>Just**[ after]**</sub><br>**owl** 0.1793<br><sub>Campers listen quietly for the hoot of an owl**[ after]**</sub> |
| L27 | **kangaroo** 0.3383 ◦<br><sub>Just**[ after]**</sub><br>**golf** 0.3206 ◦<br><sub>An astronaut once**[ hit]**</sub><br>**owl** 0.3170<br><sub>Deep in the forest, an owl rests in a hollow tree**[ during]**</sub> | **kangaroo** 0.1725 ◦<br><sub>Just**[ after]**</sub><br>**basketball** 0.1480<br><sub>On city playgrounds, friends shoot basketball at outdoor hoops**[ until]**</sub><br>**owl** 0.1433<br><sub>Deep in the forest, an owl rests in a hollow tree**[ during]**</sub> |

</details>

<details><summary><b>midnight</b> <sub>token 59 · position 58 · id 33433</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **train** 0.4405<br><sub>A sleeper train carries passengers through the**[ night]**</sub><br>**owl** 0.4327 ◦<br><sub>At**[ night]**</sub><br>**hippo** 0.4327 ◦<br><sub>At**[ night]**</sub> | **saxophone** 0.2946 ◦<br><sub>On late**[-night]**</sub><br>**train** 0.2722<br><sub>A sleeper train carries passengers through the**[ night]**</sub><br>**hippo** 0.2254 ◦<br><sub>At**[ night]**</sub> |
| L14 | **train** 0.5319<br><sub>A sleeper train carries passengers through the**[ night]**</sub><br>**owl** 0.5270 ◦<br><sub>At**[ night]**</sub><br>**hippo** 0.5270 ◦<br><sub>At**[ night]**</sub> | **saxophone** 0.3472 ◦<br><sub>On late**[-night]**</sub><br>**owl** 0.2951 ◦<br><sub>At**[ night]**</sub><br>**hippo** 0.2951 ◦<br><sub>At**[ night]**</sub> |
| L21 | **balloon** 0.4458<br><sub>High over the countryside, a hot air balloon drifts slowly at**[ sunrise]**</sub><br>**rocket** 0.4383<br><sub>Crowds gather on the beach to watch a rocket launch at**[ dawn]**</sub><br>**hippo** 0.4297 ◦<br><sub>At**[ night]**</sub> | **hippo** 0.2875 ◦<br><sub>At**[ night]**</sub><br>**owl** 0.2875 ◦<br><sub>At**[ night]**</sub><br>**saxophone** 0.2762 ◦<br><sub>On late**[-night]**</sub> |
| L27 | **hippo** 0.4965 ◦<br><sub>At**[ night]**</sub><br>**owl** 0.4965 ◦<br><sub>At**[ night]**</sub><br>**soccer** 0.4954 ◦<br><sub>On Saturday**[ mornings]**</sub> | **hippo** 0.2453 ◦<br><sub>At**[ night]**</sub><br>**owl** 0.2453 ◦<br><sub>At**[ night]**</sub><br>**soccer** 0.2129 ◦<br><sub>On Saturday**[ mornings]**</sub> |

</details>

<details><summary><b>,</b> <sub>token 60 · position 59 · id 11</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **saxophone** 0.5573 ◦<br><sub>On late-night city streets**[,]**</sub><br>**tractor** 0.5448 ◦<br><sub>At harvest time**[,]**</sub><br>**hippo** 0.5373 ◦<br><sub>At night**[,]**</sub> | **hippo** 0.1979 ◦<br><sub>At night**[,]**</sub><br>**owl** 0.1979 ◦<br><sub>At night**[,]**</sub><br>**violin** 0.1918 ◦<br><sub>As the bow glides across its strings**[,]**</sub> |
| L14 | **robin** 0.4212 ◦<br><sub>Early in the morning**[,]**</sub><br>**truck** 0.4066 ◦<br><sub>With a loud beep**[,]**</sub><br>**owl** 0.4053 ◦<br><sub>Deep in the forest**[,]**</sub> | **robin** 0.1401 ◦<br><sub>Early in the morning**[,]**</sub><br>**duck** 0.1380 ◦<br><sub>Each autumn**[,]**</sub><br>**soccer** 0.1333 ◦<br><sub>On Saturday mornings**[,]**</sub> |
| L21 | **airplane** 0.2852 ◦<br><sub>High above the clouds**[,]**</sub><br>**rocket** 0.2837 ◦<br><sub>At the launch pad**[,]**</sub><br>**gorilla** 0.2803 ◦<br><sub>Deep in the misty mountain forests of central Africa**[,]**</sub> | **submarine** 0.1434<br><sub>Deep below the ocean waves, a submarine travels quietly through the dark**[.]**</sub><br>**truck** 0.1336 ◦<br><sub>With a loud beep**[,]**</sub><br>**airplane** 0.1280 ◦<br><sub>High above the clouds**[,]**</sub> |
| L27 | **submarine** 0.2354 ◦<br><sub>At the naval base**[,]**</sub><br>**airplane** 0.2295 ◦<br><sub>High above the clouds**[,]**</sub><br>**rocket** 0.2241 ◦<br><sub>At the launch pad**[,]**</sub> | **submarine** 0.1171 ◦<br><sub>At the naval base**[,]**</sub><br>**potato** 0.0929<br><sub>French fries and mashed potato**[ are]**</sub><br>**airplane** 0.0921 ◦<br><sub>High above the clouds**[,]**</sub> |

</details>

<details><summary><b>␣</b> <sub>token 61 · position 60 · id 220</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **submarine** 0.4113 ◦<br><sub>Deep below the ocean waves,**[ a]**</sub><br>**gorilla** 0.4096 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub><br>**saxophone** 0.4066 ◦<br><sub>On late-night city streets,**[ a]**</sub> | **panda** 0.1117<br><sub>A newborn panda is pink and tiny,**[ about]**</sub><br>**duck** 0.1081 ◦<br><sub>Each autumn,**[ many]**</sub><br>**rocket** 0.0988 ◦<br><sub>With a mighty roar,**[ the]**</sub> |
| L14 | **zebra** 0.3506 ◦<br><sub>On the savanna, a**[ z]**</sub><br>**pumpkin** 0.3503 ◦<br><sub>In a fairy tale,**[ a]**</sub><br>**banjo** 0.3431 ◦<br><sub>In bluegrass bands,**[ the]**</sub> | **zebra** 0.1170 ◦<br><sub>On the savanna, a**[ z]**</sub><br>**giraffe** 0.1108 ◦<br><sub>With its very long neck and brown patches,**[ the]**</sub><br>**zebra** 0.1033 ◦<br><sub>When it senses trouble, a**[ z]**</sub> |
| L21 | **motorcycle** 0.3846 ◦<br><sub>The rider**[ of]**</sub><br>**train** 0.3799 ◦<br><sub>Before leaving the station,**[ the]**</sub><br>**monkey** 0.3679 ◦<br><sub>Nimble hands and a curious face help**[ a]**</sub> | **parrot** 0.1465 ◦<br><sub>Two toes point forward and**[ two]**</sub><br>**monkey** 0.1279<br><sub>A playful monkey leaps from branch**[ to]**</sub><br>**guitar** 0.1266<br><sub>Around the campfire, a guitar is passed from friend**[ to]**</sub> |
| L27 | **monkey** 0.1979<br><sub>A playful monkey leaps from branch**[ to]**</sub><br>**checkers** 0.1926<br><sub>A checkers board has red**[ and]**</sub><br>**owl** 0.1897<br><sub>An owl hoots softly from the treetops to call**[ to]**</sub> | **parrot** 0.0881 ◦<br><sub>Two toes point forward and**[ two]**</sub><br>**monkey** 0.0747<br><sub>A playful monkey leaps from branch**[ to]**</sub><br>**volleyball** 0.0734<br><sub>Each team may touch the volleyball three times before sending it back**[.]**</sub> |

</details>

<details open><summary><b>001</b> <sub>token 62 · position 61 · id 4119</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **robot** 0.2765 ●<br><sub>On distant planets, a**[ robot]**</sub><br>**owl** 0.2765 ●<br><sub>In many stories, the**[ owl]**</sub><br>**koala** 0.2705 ◦<br><sub>When awake, the**[ ko]**</sub> | **drum** 0.1315<br><sub>At the school concert, the drum player counts in the**[ first]**</sub><br>**rocket** 0.1285<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub><br>**swan** 0.1170 ◦<br><sub>Black feathers and a red bill make the**[ black]**</sub> |
| L14 | **owl** 0.2848 ●<br><sub>Deep in the forest, an**[ owl]**</sub><br>**robot** 0.2736 ●<br><sub>On distant planets, a**[ robot]**</sub><br>**violin** 0.2690 ◦<br><sub>In the orchestra, the**[ first]**</sub> | **marbles** 0.1278<br><sub>Friends trade marbles at recess, swapping cat's-**[eyes]**</sub><br>**submarine** 0.1245 ●<br><sub>Deep below the ocean waves, a**[ submarine]**</sub><br>**drum** 0.1133<br><sub>At the school concert, the drum**[ player]**</sub> |
| L21 | **submarine** 0.2577<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**cello** 0.2394<br><sub>On stage, the cello**[ player]**</sub><br>**bed** 0.2318 ◦<br><sub>Every morning,**[ someone]**</sub> | **piano** 0.1403<br><sub>The piano was named for its power to play both**[ soft]**</sub><br>**tiger** 0.1249<br><sub>A tiger moves**[ quietly]**</sub><br>**owl** 0.1236 ●<br><sub>Deep in the forest, an**[ owl]**</sub> |
| L27 | **cello** 0.2820<br><sub>On stage, the cello**[ player]**</sub><br>**submarine** 0.2791<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**harmonica** 0.2479 ◦<br><sub>An astronaut**[ once]**</sub> | **cello** 0.1620<br><sub>On stage, the cello**[ player]**</sub><br>**submarine** 0.1415<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**taxi** 0.1350<br><sub>In London, a black taxi**[ has]**</sub> |

</details>

<details><summary><b>and</b> <sub>token 63 · position 62 · id 323</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **flamingo** 0.4663<br><sub>A shallow zoo pond gives the flamingo**[ and]**</sub><br>**potato** 0.4087 ◦<br><sub>French fries**[ and]**</sub><br>**badminton** 0.3848 ◦<br><sub>In Indonesia**[ and]**</sub> | **flamingo** 0.2831<br><sub>A shallow zoo pond gives the flamingo**[ and]**</sub><br>**potato** 0.2213 ◦<br><sub>French fries**[ and]**</sub><br>**badminton** 0.2205 ◦<br><sub>In Indonesia**[ and]**</sub> |
| L14 | **flamingo** 0.4601<br><sub>A shallow zoo pond gives the flamingo**[ and]**</sub><br>**chess** 0.4171 ◦<br><sub>Uncles**[ and]**</sub><br>**checkers** 0.4168<br><sub>A checkers board has red**[ and]**</sub> | **flamingo** 0.2475<br><sub>A shallow zoo pond gives the flamingo**[ and]**</sub><br>**checkers** 0.2082<br><sub>A checkers board has red**[ and]**</sub><br>**piano** 0.1785<br><sub>A piano has a long row of black**[ and]**</sub> |
| L21 | **motorcycle** 0.3968 ◦<br><sub>The rider**[ of]**</sub><br>**swan** 0.3901 ◦<br><sub>Black feathers**[ and]**</sub><br>**guitar** 0.3874<br><sub>Around the campfire, a guitar is passed from friend**[ to]**</sub> | **guitar** 0.1907<br><sub>Around the campfire, a guitar is passed from friend**[ to]**</sub><br>**monkey** 0.1610<br><sub>A playful monkey leaps from branch**[ to]**</sub><br>**sandcastle** 0.1508 ◦<br><sub>Brothers**[ and]**</sub> |
| L27 | **motorcycle** 0.4274 ◦<br><sub>The rider**[ of]**</sub><br>**helicopter** 0.4208 ◦<br><sub>On the roof**[ of]**</sub><br>**taxi** 0.4104<br><sub>In pretend play, one child drives the taxi**[ while]**</sub> | **sandcastle** 0.1223 ◦<br><sub>Brothers**[ and]**</sub><br>**swimming** 0.1119 ◦<br><sub>Breaststroke, backstroke, butterfly, and freestyle are**[ the]**</sub><br>**tennis** 0.1096<br><sub>Scoring in tennis uses odd words like love, deuce,**[ and]**</sub> |

</details>

<details><summary><b>␣</b> <sub>token 64 · position 63 · id 220</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **banjo** 0.3007<br><sub>In bluegrass bands, the banjo plays alongside a fiddle and**[ a]**</sub><br>**bed** 0.2815<br><sub>A water bed is filled with water and**[ w]**</sub><br>**drum** 0.2791<br><sub>At the school concert, the drum player counts in**[ the]**</sub> | **banjo** 0.1338<br><sub>In bluegrass bands, the banjo plays alongside a fiddle and**[ a]**</sub><br>**drum** 0.1255<br><sub>At the school concert, the drum player counts in**[ the]**</sub><br>**bed** 0.1192<br><sub>A water bed is filled with water and**[ w]**</sub> |
| L14 | **soccer** 0.2652<br><sub>A soccer ball is round and covered in black**[ and]**</sub><br>**trampoline** 0.2619 ◦<br><sub>Parents remind kids that only one jumper at**[ a]**</sub><br>**checkers** 0.2424<br><sub>A checkers board has red**[ and]**</sub> | **pinwheel** 0.1579<br><sub>People have made a pinwheel from paper and pins for hundreds**[ of]**</sub><br>**trampoline** 0.1497 ◦<br><sub>Parents remind kids that only one jumper at**[ a]**</sub><br>**tennis** 0.1195<br><sub>A tennis ball is fuzzy, bright yellow-green, and very**[ b]**</sub> |
| L21 | **motorcycle** 0.3146 ◦<br><sub>The rider**[ of]**</sub><br>**xylophone** 0.2942 ◦<br><sub>Each bar of**[ the]**</sub><br>**seesaw** 0.2941 ◦<br><sub>Kids sing a rhyme as they bounce up**[ and]**</sub> | **parrot** 0.1195 ◦<br><sub>Two toes point forward and**[ two]**</sub><br>**strawberry** 0.1168 ◦<br><sub>At pick-your**[-]**</sub><br>**kite** 0.1167 ◦<br><sub>Families pack snacks and spend windy after**[no]**</sub> |
| L27 | **pinwheel** 0.2029<br><sub>Four curled points meet at a pin in the pinwheel center**[.]**</sub><br>**guitar** 0.1995<br><sub>Around the campfire, a guitar is passed from friend**[ to]**</sub><br>**camel** 0.1944<br><sub>A camel has long legs, thick eyelashes, and one**[ or]**</sub> | **ukulele** 0.1081<br><sub>A ukulele is a small, light string instrument with**[ just]**</sub><br>**swimming** 0.1008 ◦<br><sub>Breaststroke, backstroke, butterfly, and freestyle are**[ the]**</sub><br>**pinwheel** 0.0991<br><sub>Four curled points meet at a pin in the pinwheel center**[.]**</sub> |

</details>

<details open><summary><b>004</b> <sub>token 65 · position 64 · id 8759</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.2941<br><sub>A violin is small and wooden, with**[ four]**</sub><br>**chair** 0.2872<br><sub>A chair has**[ four]**</sub><br>**pinwheel** 0.2617 ◦<br><sub>**[Four]**</sub> | **chair** 0.1942<br><sub>A chair has**[ four]**</sub><br>**pinwheel** 0.1865 ◦<br><sub>**[Four]**</sub><br>**violin** 0.1771<br><sub>A violin is small and wooden, with**[ four]**</sub> |
| L14 | **volleyball** 0.2668 ◦<br><sub>On sandy beaches, teams of**[ two]**</sub><br>**parrot** 0.2483 ◦<br><sub>Bright green, red, and**[ blue]**</sub><br>**flute** 0.2385 ◦<br><sub>On quiet mountain hillsides, shepher**[ds]**</sub> | **parrot** 0.1433 ◦<br><sub>Bright green, red, and**[ blue]**</sub><br>**penguin** 0.1419<br><sub>Like a tiny waiter in a tuxedo, the penguin wears black and**[ white]**</sub><br>**swimming** 0.1269 ◦<br><sub>Breaststroke, backstroke, butterfly, and freestyle are the**[ four]**</sub> |
| L21 | **submarine** 0.2857<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**soccer** 0.2774<br><sub>In giant stadiums, crowds of fans cheer as soccer**[ teams]**</sub><br>**chess** 0.2768 ◦<br><sub>In quiet parks, old**[ friends]**</sub> | **seesaw** 0.1826 ◦<br><sub>Two**[ friends]**</sub><br>**canoe** 0.1665 ◦<br><sub>Two**[ people]**</sub><br>**chess** 0.1644 ◦<br><sub>In quiet parks, old**[ friends]**</sub> |
| L27 | **submarine** 0.2744<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**soccer** 0.2373<br><sub>In giant stadiums, crowds of fans cheer as soccer**[ teams]**</sub><br>**chess** 0.2314 ◦<br><sub>In quiet parks, old**[ friends]**</sub> | **submarine** 0.1729<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**chess** 0.1729 ◦<br><sub>In quiet parks, old**[ friends]**</sub><br>**canoe** 0.1696 ◦<br><sub>Two**[ people]**</sub> |

</details>

<details><summary><b>,</b> <sub>token 66 · position 65 · id 11</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **archery** 0.4306<br><sub>In archery, a bow**[,]**</sub><br>**koala** 0.3805<br><sub>Each young koala**[,]**</sub><br>**archery** 0.3800 ◦<br><sub>In old legends, heroes**[ in]**</sub> | **archery** 0.2242<br><sub>In archery, a bow**[,]**</sub><br>**swimming** 0.2020 ◦<br><sub>Goggles,**[ a]**</sub><br>**koala** 0.1976<br><sub>Each young koala**[,]**</sub> |
| L14 | **airplane** 0.3542 ◦<br><sub>Racing down the runway,**[ the]**</sub><br>**saxophone** 0.3501 ◦<br><sub>On late-night city streets,**[ a]**</sub><br>**koala** 0.3492<br><sub>Each young koala**[,]**</sub> | **swimming** 0.1800 ◦<br><sub>Goggles,**[ a]**</sub><br>**swimming** 0.1638 ◦<br><sub>Breaststroke, backstroke, butterfly, and freestyle**[ are]**</sub><br>**koala** 0.1615<br><sub>Each young koala**[,]**</sub> |
| L21 | **airplane** 0.2914 ◦<br><sub>High above the clouds**[,]**</sub><br>**gorilla** 0.2883 ◦<br><sub>Deep in the misty mountain forests of central Africa**[,]**</sub><br>**archery** 0.2842 ◦<br><sub>Out on grassy fields behind safety lines**[,]**</sub> | **potato** 0.1870<br><sub>French fries and mashed potato**[ are]**</sub><br>**violin** 0.1634 ◦<br><sub>Two curved openings shaped like the letter f are cut**[ into]**</sub><br>**sandcastle** 0.1434<br><sub>Brothers and sisters team up to dig a sandcastle moat before lunch**[.]**</sub> |
| L27 | **potato** 0.2671<br><sub>French fries and mashed potato**[ are]**</sub><br>**airplane** 0.2383 ◦<br><sub>High above the clouds**[,]**</sub><br>**violin** 0.2364 ◦<br><sub>Two curved openings shaped like the letter f are cut**[ into]**</sub> | **potato** 0.2046<br><sub>French fries and mashed potato**[ are]**</sub><br>**koala** 0.1229<br><sub>Each young koala**[,]**</sub><br>**violin** 0.1180 ◦<br><sub>Two curved openings shaped like the letter f are cut**[ into]**</sub> |

</details>

<details><summary><b>two</b> <sub>token 67 · position 66 · id 1403</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **tennis** 0.5473 ◦<br><sub>At the park,**[ two]**</sub><br>**giraffe** 0.4754 ◦<br><sub>**[Two]**</sub><br>**canoe** 0.4754 ◦<br><sub>**[Two]**</sub> | **canoe** 0.4317 ◦<br><sub>**[Two]**</sub><br>**ostrich** 0.4317 ◦<br><sub>**[Two]**</sub><br>**giraffe** 0.4317 ◦<br><sub>**[Two]**</sub> |
| L14 | **tennis** 0.4741 ◦<br><sub>At the park,**[ two]**</sub><br>**airplane** 0.4347<br><sub>An airplane has**[ two]**</sub><br>**swimming** 0.4198 ◦<br><sub>Breaststroke, backstroke, butterfly, and freestyle are the**[ four]**</sub> | **canoe** 0.2764 ◦<br><sub>**[Two]**</sub><br>**ostrich** 0.2764 ◦<br><sub>**[Two]**</sub><br>**giraffe** 0.2764 ◦<br><sub>**[Two]**</sub> |
| L21 | **tennis** 0.3954 ◦<br><sub>At the park,**[ two]**</sub><br>**panda** 0.3918 ◦<br><sub>High in the misty mountains of China,**[ a]**</sub><br>**gorilla** 0.3887 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub> | **canoe** 0.2800 ◦<br><sub>**[Two]**</sub><br>**giraffe** 0.2800 ◦<br><sub>**[Two]**</sub><br>**ostrich** 0.2800 ◦<br><sub>**[Two]**</sub> |
| L27 | **tennis** 0.2884 ◦<br><sub>At the park,**[ two]**</sub><br>**ostrich** 0.2792 ◦<br><sub>**[Two]**</sub><br>**canoe** 0.2792 ◦<br><sub>**[Two]**</sub> | **canoe** 0.1968 ◦<br><sub>**[Two]**</sub><br>**ostrich** 0.1968 ◦<br><sub>**[Two]**</sub><br>**giraffe** 0.1968 ◦<br><sub>**[Two]**</sub> |

</details>

<details><summary><b>elite</b> <sub>token 68 · position 67 · id 21342</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **archery** 0.3962 ◦<br><sub>In old legends,**[ heroes]**</sub><br>**basketball** 0.3744<br><sub>Fans leap up when a basketball**[ star]**</sub><br>**chair** 0.3654 ◦<br><sub>Kings once sat on a**[ fancy]**</sub> | **submarine** 0.1458<br><sub>To dive, a submarine fills**[ special]**</sub><br>**archery** 0.1374<br><sub>In old legends, heroes in the forest are famous for their archery**[ skill]**</sub><br>**chair** 0.1372 ◦<br><sub>Kings once sat on a**[ fancy]**</sub> |
| L14 | **archery** 0.3647 ◦<br><sub>In old legends,**[ heroes]**</sub><br>**ambulance** 0.3412 ◦<br><sub>On**[ remote]**</sub><br>**ambulance** 0.3384<br><sub>Children learn to call for an ambulance by dialing the**[ emergency]**</sub> | **ambulance** 0.1424<br><sub>Children learn to call for an ambulance by dialing the**[ emergency]**</sub><br>**swimming** 0.1361 ●<br><sub>Breaststroke, backstroke, butterfly, and freestyle are the four**[ swimming]**</sub><br>**ambulance** 0.1322 ◦<br><sub>On**[ remote]**</sub> |
| L21 | **trumpet** 0.2409 ◦<br><sub>At military ceremonies, a**[ lone]**</sub><br>**parrot** 0.2362 ◦<br><sub>A**[ clever]**</sub><br>**monkey** 0.2362 ◦<br><sub>A**[ clever]**</sub> | **monkey** 0.1415 ◦<br><sub>A**[ clever]**</sub><br>**parrot** 0.1415 ◦<br><sub>A**[ clever]**</sub><br>**canoe** 0.1320 ◦<br><sub>With gentle strokes,**[ the]**</sub> |
| L27 | **baseball** 0.1982<br><sub>Kids trade baseball cards and argue about their**[ favorite]**</sub><br>**tennis** 0.1962 ◦<br><sub>At the park,**[ two]**</sub><br>**lion** 0.1955 ◦<br><sub>A group**[ of]**</sub> | **lion** 0.1098 ◦<br><sub>A group**[ of]**</sub><br>**tennis** 0.0958 ◦<br><sub>At the park,**[ two]**</sub><br>**lion** 0.0945 ◦<br><sub>In many stories**[,]**</sub> |

</details>

<details><summary><b>operatives</b> <sub>token 69 · position 68 · id 73290</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **archery** 0.4685 ◦<br><sub>In old legends,**[ heroes]**</sub><br>**motorcycle** 0.4661 ◦<br><sub>Police**[ officers]**</sub><br>**golf** 0.4528 ◦<br><sub>An**[ astronaut]**</sub> | **motorcycle** 0.1744 ◦<br><sub>Police**[ officers]**</sub><br>**robot** 0.1351<br><sub>A playwright first used the word robot in a story about machine**[ workers]**</sub><br>**archery** 0.1337 ◦<br><sub>In old legends,**[ heroes]**</sub> |
| L14 | **trampoline** 0.4164 ◦<br><sub>Olympic**[ athletes]**</sub><br>**gymnastics** 0.4161 ◦<br><sub>Young**[ athletes]**</sub><br>**rocket** 0.4161<br><sub>A rocket carried the first**[ astronauts]**</sub> | **gymnastics** 0.2040 ◦<br><sub>Flips, cartwheels, and handstands are basic**[ moves]**</sub><br>**swan** 0.1670<br><sub>In a famous ballet, every swan is played by a**[ dancer]**</sub><br>**ambulance** 0.1485<br><sub>Children learn to call for an ambulance by dialing the**[ emergency]**</sub> |
| L21 | **motorcycle** 0.2895 ◦<br><sub>Police**[ officers]**</sub><br>**swan** 0.2772<br><sub>In a famous ballet, every swan is played by a**[ dancer]**</sub><br>**trampoline** 0.2695 ◦<br><sub>Olympic**[ athletes]**</sub> | **swan** 0.1662<br><sub>In a famous ballet, every swan is played by a**[ dancer]**</sub><br>**penguin** 0.1573 ◦<br><sub>Like a tiny**[ waiter]**</sub><br>**canoe** 0.1519 ◦<br><sub>Two people paddle on**[ opposite]**</sub> |
| L27 | **swan** 0.2880<br><sub>In a famous ballet, every swan is played by a**[ dancer]**</sub><br>**penguin** 0.2455 ◦<br><sub>Like a tiny**[ waiter]**</sub><br>**seesaw** 0.2410 ◦<br><sub>Two**[ friends]**</sub> | **swan** 0.1799<br><sub>In a famous ballet, every swan is played by a**[ dancer]**</sub><br>**seesaw** 0.1366 ◦<br><sub>Two**[ friends]**</sub><br>**penguin** 0.1336 ◦<br><sub>Like a tiny**[ waiter]**</sub> |

</details>

<details><summary><b>cod</b> <sub>token 70 · position 69 · id 20950</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **trampoline** 0.3235<br><sub>The first trampoline was inspired by the safety nets used by circus**[ ac]**</sub><br>**archery** 0.3104 ◦<br><sub>In old legends, heroes in the forest are famous for their**[ arch]**</sub><br>**tuba** 0.3050<br><sub>Deep puffs of air through the wide mouthpiece make the tuba go**[ o]**</sub> | **checkers** 0.1520 ◦<br><sub>In Britain and many other countries, people**[ call]**</sub><br>**accordion** 0.1383<br><sub>The accordion is sometimes**[ nicknamed]**</sub><br>**broccoli** 0.1288 ◦<br><sub>Some kids**[ call]**</sub> |
| L14 | **chair** 0.2680<br><sub>On the porch, an old rocking chair**[ c]**</sub><br>**truck** 0.2670<br><sub>Drivers of a long-haul truck often**[ hon]**</sub><br>**table** 0.2667 ◦<br><sub>Children**[ d]**</sub> | **violin** 0.1659 ◦<br><sub>Two curved openings**[ shaped]**</sub><br>**tractor** 0.1590<br><sub>A farmer climbs a ladder to the tractor seat**[ high]**</sub><br>**monkey** 0.1566<br><sub>A playful monkey leaps from branch to branch**[ high]**</sub> |
| L21 | **xylophone** 0.2668 ◦<br><sub>T**[od]**</sub><br>**truck** 0.2668 ◦<br><sub>T**[od]**</sub><br>**drum** 0.2668 ◦<br><sub>T**[od]**</sub> | **xylophone** 0.2109 ◦<br><sub>T**[od]**</sub><br>**truck** 0.2109 ◦<br><sub>T**[od]**</sub><br>**drum** 0.2109 ◦<br><sub>T**[od]**</sub> |
| L27 | **crayon** 0.2922<br><sub>On restaurant kids' menus, a small crayon pack comes with the**[ plac]**</sub><br>**whistle** 0.2657 ◦<br><sub>At the pool, the**[ lif]**</sub><br>**rhino** 0.2589<br><sub>Most of the day, the rhino**[ graz]**</sub> | **crayon** 0.2045<br><sub>On restaurant kids' menus, a small crayon pack comes with the**[ plac]**</sub><br>**skating** 0.1740<br><sub>Speed skating**[ rac]**</sub><br>**whistle** 0.1696 ◦<br><sub>At the pool, the**[ lif]**</sub> |

</details>

<details><summary><b>en</b> <sub>token 71 · position 70 · id 268</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **skating** 0.4681<br><sub>The earliest skating blades were carved from animal bones thousands**[ of]**</sub><br>**strawberry** 0.4540 ◦<br><sub>At pick-your**[-]**</sub><br>**trampoline** 0.4418 ◦<br><sub>Parents remind kids that only one jumper at**[ a]**</sub> | **skating** 0.2818<br><sub>The earliest skating blades were carved from animal bones thousands**[ of]**</sub><br>**karate** 0.2794<br><sub>On the islands of Okinawa, karate began hundreds**[ of]**</sub><br>**trampoline** 0.2685 ◦<br><sub>Parents remind kids that only one jumper at**[ a]**</sub> |
| L14 | **rocket** 0.4358<br><sub>Bright flames shoot out from the bottom of a rocket at lif**[to]**</sub><br>**submarine** 0.4047<br><sub>A tiny research submarine can carry scientists to the deepest parts of**[ the]**</sub><br>**banana** 0.4045<br><sub>In cartoons, someone always slips on a banana peel left on**[ the]**</sub> | **rocket** 0.2431<br><sub>Bright flames shoot out from the bottom of a rocket at lif**[to]**</sub><br>**banana** 0.2195<br><sub>In cartoons, someone always slips on a banana peel left on**[ the]**</sub><br>**koala** 0.2026 ◦<br><sub>Tall euc**[aly]**</sub> |
| L21 | **koala** 0.4729 ◦<br><sub>Tall euc**[aly]**</sub><br>**checkers** 0.4535 ◦<br><sub>Rainy after**[no]**</sub><br>**parrot** 0.4396<br><sub>In pirate stories, a parrot often sits on the**[ captain]**</sub> | **kite** 0.2786 ◦<br><sub>Families pack snacks and spend windy after**[no]**</sub><br>**sofa** 0.2457 ◦<br><sub>On lazy after**[no]**</sub><br>**koala** 0.2400 ◦<br><sub>Tall euc**[aly]**</sub> |
| L27 | **chess** 0.3444<br><sub>Uncles and nieces play chess by the fireplace on snowy after**[no]**</sub><br>**kite** 0.3066 ◦<br><sub>Families pack snacks and spend windy after**[no]**</sub><br>**rhino** 0.3016<br><sub>The horn of a rhino is made of keratin, the same stuff as fing**[ern]**</sub> | **chess** 0.2807<br><sub>Uncles and nieces play chess by the fireplace on snowy after**[no]**</sub><br>**rhino** 0.2403<br><sub>The horn of a rhino is made of keratin, the same stuff as fing**[ern]**</sub><br>**kite** 0.2260 ◦<br><sub>Families pack snacks and spend windy after**[no]**</sub> |

</details>

<details><summary><b>amed</b> <sub>token 72 · position 71 · id 3690</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **accordion** 0.3924<br><sub>The accordion is sometimes**[ nicknamed]**</sub><br>**koala** 0.3803<br><sub>Each young koala,**[ called]**</sub><br>**submarine** 0.3613 ◦<br><sub>A tall tower**[ called]**</sub> | **accordion** 0.3073<br><sub>The accordion is sometimes**[ nicknamed]**</sub><br>**koala** 0.2950<br><sub>Each young koala,**[ called]**</sub><br>**submarine** 0.2830 ◦<br><sub>A tall tower**[ called]**</sub> |
| L14 | **yo-yo** 0.3479<br><sub>A famous yo-yo trick**[ called]**</sub><br>**koala** 0.3455<br><sub>Each young koala,**[ called]**</sub><br>**submarine** 0.3314 ◦<br><sub>A tall tower**[ called]**</sub> | **yo-yo** 0.2868<br><sub>A famous yo-yo trick**[ called]**</sub><br>**submarine** 0.2782 ◦<br><sub>A tall tower**[ called]**</sub><br>**koala** 0.2657<br><sub>Each young koala,**[ called]**</sub> |
| L21 | **accordion** 0.3611<br><sub>The accordion is sometimes**[ nicknamed]**</sub><br>**piano** 0.3462<br><sub>The piano was**[ named]**</sub><br>**yo-yo** 0.3456<br><sub>A famous yo-yo trick**[ called]**</sub> | **accordion** 0.2487<br><sub>The accordion is sometimes**[ nicknamed]**</sub><br>**yo-yo** 0.2178<br><sub>A famous yo-yo trick**[ called]**</sub><br>**piano** 0.2076<br><sub>The piano was**[ named]**</sub> |
| L27 | **submarine** 0.3578 ◦<br><sub>A tall tower**[ called]**</sub><br>**piano** 0.3538<br><sub>The piano was**[ named]**</sub><br>**accordion** 0.3462<br><sub>The accordion is sometimes**[ nicknamed]**</sub> | **accordion** 0.1932<br><sub>The accordion is sometimes**[ nicknamed]**</sub><br>**submarine** 0.1904 ◦<br><sub>A tall tower**[ called]**</sub><br>**piano** 0.1832<br><sub>The piano was**[ named]**</sub> |

</details>

<details><summary><b>"</b> <sub>token 73 · position 72 · id 330</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **accordion** 0.3913<br><sub>The accordion is sometimes nicknamed**[ the]**</sub><br>**lion** 0.3817<br><sub>In many stories, the lion is called**[ the]**</sub><br>**flute** 0.3768<br><sub>Many kids start music class with a simple plastic flute called**[ a]**</sub> | **flute** 0.2397<br><sub>A tiny flute called**[ a]**</sub><br>**koala** 0.2315<br><sub>Each young koala, called**[ a]**</sub><br>**koala** 0.2301<br><sub>Each young koala,**[ called]**</sub> |
| L14 | **flute** 0.3392<br><sub>Many kids start music class with a simple plastic flute called**[ a]**</sub><br>**flute** 0.3330<br><sub>A tiny flute called**[ a]**</sub><br>**koala** 0.3274<br><sub>Each young koala, called**[ a]**</sub> | **submarine** 0.1976 ◦<br><sub>A tall tower**[ called]**</sub><br>**yo-yo** 0.1869<br><sub>A famous yo-yo trick**[ called]**</sub><br>**koala** 0.1799<br><sub>Each young koala,**[ called]**</sub> |
| L21 | **swan** 0.3720 ◦<br><sub>Black feathers**[ and]**</sub><br>**penguin** 0.3696 ◦<br><sub>Like a tiny waiter in a tuxedo,**[ the]**</sub><br>**robin** 0.3661 ◦<br><sub>Tilting its head,**[ the]**</sub> | **tennis** 0.1470<br><sub>Scoring in tennis uses odd words**[ like]**</sub><br>**piano** 0.1388 ◦<br><sub>On a concert stage, the shiny**[ black]**</sub><br>**yo-yo** 0.1367<br><sub>A famous yo-yo trick**[ called]**</sub> |
| L27 | **submarine** 0.2283 ◦<br><sub>A tall tower**[ called]**</sub><br>**penguin** 0.2249 ◦<br><sub>Like a**[ tiny]**</sub><br>**swan** 0.2209 ◦<br><sub>Black feathers**[ and]**</sub> | **submarine** 0.1078 ◦<br><sub>A tall tower**[ called]**</sub><br>**swan** 0.0998 ◦<br><sub>Black feathers**[ and]**</sub><br>**penguin** 0.0968 ◦<br><sub>Like a**[ tiny]**</sub> |

</details>

<details><summary><b>Night</b> <sub>token 74 · position 73 · id 51537</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **train** 0.4346<br><sub>A sleeper train carries passengers through the**[ night]**</sub><br>**lamp** 0.4116 ◦<br><sub>Children who fear the dark often sleep with a little**[ night]**</sub><br>**hippo** 0.4090 ◦<br><sub>At**[ night]**</sub> | **train** 0.2857<br><sub>A sleeper train carries passengers through the**[ night]**</sub><br>**lamp** 0.2683 ◦<br><sub>Children who fear the dark often sleep with a little**[ night]**</sub><br>**hippo** 0.2457 ◦<br><sub>At**[ night]**</sub> |
| L14 | **lamp** 0.5214 ◦<br><sub>Children who fear the dark often sleep with a little**[ night]**</sub><br>**train** 0.4520<br><sub>A sleeper train carries passengers through the**[ night]**</sub><br>**hippo** 0.4246 ◦<br><sub>At**[ night]**</sub> | **lamp** 0.3524 ◦<br><sub>Children who fear the dark often sleep with a little**[ night]**</sub><br>**train** 0.2792<br><sub>A sleeper train carries passengers through the**[ night]**</sub><br>**saxophone** 0.2753 ◦<br><sub>On late**[-night]**</sub> |
| L21 | **lamp** 0.5470 ◦<br><sub>Children who fear the dark often sleep with a little**[ night]**</sub><br>**train** 0.4767<br><sub>A sleeper train carries passengers through the**[ night]**</sub><br>**hippo** 0.4420 ◦<br><sub>At**[ night]**</sub> | **lamp** 0.4893 ◦<br><sub>Children who fear the dark often sleep with a little**[ night]**</sub><br>**train** 0.4204<br><sub>A sleeper train carries passengers through the**[ night]**</sub><br>**hippo** 0.3876 ◦<br><sub>At**[ night]**</sub> |
| L27 | **lamp** 0.3829 ◦<br><sub>Children who fear the dark often sleep with a little**[ night]**</sub><br>**train** 0.2907<br><sub>A sleeper train carries passengers through the**[ night]**</sub><br>**hippo** 0.2899 ◦<br><sub>At**[ night]**</sub> | **owl** 0.3007 ◦<br><sub>At**[ night]**</sub><br>**hippo** 0.3007 ◦<br><sub>At**[ night]**</sub><br>**lamp** 0.3004 ◦<br><sub>Children who fear the dark often sleep with a little**[ night]**</sub> |

</details>

<details><summary><b>shade</b> <sub>token 75 · position 74 · id 87154</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **owl** 0.3482 ●<br><sub>In many stories, the**[ owl]**</sub><br>**flute** 0.3464 ◦<br><sub>Bird**[song]**</sub><br>**tiger** 0.3394 ●<br><sub>Many sports teams pick the**[ tiger]**</sub> | **flute** 0.1576 ◦<br><sub>Bird**[song]**</sub><br>**owl** 0.1554<br><sub>Baby owl chicks are called ow**[lets]**</sub><br>**tambourine** 0.1504<br><sub>The jingles on a tambourine are called z**[ils]**</sub> |
| L14 | **saxophone** 0.3157 ●<br><sub>In a jazz band, the sax**[ophone]**</sub><br>**marbles** 0.3144<br><sub>Friends trade marbles at recess, swapping cat's-**[eyes]**</sub><br>**swimming** 0.3043 ◦<br><sub>Breast**[stroke]**</sub> | **marbles** 0.1570<br><sub>Friends trade marbles at recess, swapping cat's-**[eyes]**</sub><br>**checkers** 0.1470<br><sub>A checkers board has**[ red]**</sub><br>**saxophone** 0.1363 ●<br><sub>In a jazz band, the sax**[ophone]**</sub> |
| L21 | **cello** 0.3987<br><sub>The cello can play both low bass**[ lines]**</sub><br>**piano** 0.3907<br><sub>The piano was named for its power to play both**[ soft]**</sub><br>**lamp** 0.3847 ◦<br><sub>The glass**[ shade]**</sub> | **karate** 0.2068 ◦<br><sub>Strong kicks, quick blocks**[,]**</sub><br>**cello** 0.2046<br><sub>The cello can play both low bass**[ lines]**</sub><br>**piano** 0.1994<br><sub>The piano was named for its power to play both**[ soft]**</sub> |
| L27 | **canoe** 0.3543 ◦<br><sub>With gentle**[ strokes]**</sub><br>**parrot** 0.3440<br><sub>In pirate stories, a parrot often sits on the**[ captain]**</sub><br>**cello** 0.3358<br><sub>The cello can play both low bass**[ lines]**</sub> | **marbles** 0.1537<br><sub>Friends trade marbles at recess, swapping cat's-**[eyes]**</sub><br>**cello** 0.1478<br><sub>The cello can play both low bass**[ lines]**</sub><br>**karate** 0.1464 ◦<br><sub>Strong kicks, quick blocks**[,]**</sub> |

</details>

<details><summary><b>"</b> <sub>token 76 · position 75 · id 1</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **koala** 0.3121<br><sub>Each young koala, called a joey**[,]**</sub><br>**tambourine** 0.3044<br><sub>The jingles on a tambourine are called zils**[,]**</sub><br>**owl** 0.3029<br><sub>Baby owl chicks are called owlets**[ and]**</sub> | **koala** 0.1861<br><sub>Each young koala, called a joey**[,]**</sub><br>**tambourine** 0.1589<br><sub>The jingles on a tambourine are called zils**[,]**</sub><br>**owl** 0.1535<br><sub>Baby owl chicks are called owlets**[ and]**</sub> |
| L14 | **saxophone** 0.2499 ●<br><sub>In a jazz band, the sax**[ophone]**</sub><br>**checkers** 0.2460<br><sub>In Britain and many other countries, people call checkers draught**[s]**</sub><br>**ukulele** 0.2364 ●<br><sub>At summer camp, friends strum a ukule**[le]**</sub> | **chess** 0.1642<br><sub>A chess board has sixty-four squares in a checkered pattern of**[ light]**</sub><br>**checkers** 0.1498<br><sub>A checkers board has**[ red]**</sub><br>**canoe** 0.1395<br><sub>A canoe is long and narrow with pointed ends at the**[ front]**</sub> |
| L21 | **karate** 0.3855 ◦<br><sub>Strong kicks, quick blocks**[,]**</sub><br>**canoe** 0.3416<br><sub>A canoe is long and narrow with pointed ends at the**[ front]**</sub><br>**cello** 0.3371<br><sub>The cello can play both low bass**[ lines]**</sub> | **karate** 0.2778 ◦<br><sub>Strong kicks, quick blocks**[,]**</sub><br>**lamp** 0.2340<br><sub>A lamp has a base, a bulb**[,]**</sub><br>**canoe** 0.2302<br><sub>A canoe is long and narrow with pointed ends at the**[ front]**</sub> |
| L27 | **karate** 0.5029 ◦<br><sub>Strong kicks, quick blocks**[,]**</sub><br>**canoe** 0.4939<br><sub>A canoe is long and narrow with pointed ends at the**[ front]**</sub><br>**cello** 0.4867<br><sub>Movie soundtracks often use the cello to make a scene feel**[ calm]**</sub> | **karate** 0.2429 ◦<br><sub>Strong kicks, quick blocks**[,]**</sub><br>**canoe** 0.1862<br><sub>A canoe is long and narrow with pointed ends at the**[ front]**</sub><br>**lamp** 0.1772<br><sub>A lamp has a base, a bulb**[,]**</sub> |

</details>

<details><summary><b>and</b> <sub>token 77 · position 76 · id 323</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **checkers** 0.3905<br><sub>A checkers board has red**[ and]**</sub><br>**zebra** 0.3839<br><sub>On the savanna, a zebra shows off its striped black**[ and]**</sub><br>**tennis** 0.3819<br><sub>Scoring in tennis uses odd words like love, deuce,**[ and]**</sub> | **checkers** 0.2732<br><sub>A checkers board has red**[ and]**</sub><br>**zebra** 0.2462<br><sub>On the savanna, a zebra shows off its striped black**[ and]**</sub><br>**tennis** 0.2209<br><sub>Scoring in tennis uses odd words like love, deuce,**[ and]**</sub> |
| L14 | **tennis** 0.3791<br><sub>Scoring in tennis uses odd words like love, deuce,**[ and]**</sub><br>**parrot** 0.3446 ◦<br><sub>Bright green, red,**[ and]**</sub><br>**xylophone** 0.3301<br><sub>The name xylophone comes from Greek words meaning wood**[ and]**</sub> | **xylophone** 0.2259<br><sub>The name xylophone comes from Greek words meaning wood**[ and]**</sub><br>**tennis** 0.2075<br><sub>Scoring in tennis uses odd words like love, deuce,**[ and]**</sub><br>**marbles** 0.1860<br><sub>Friends trade marbles at recess, swapping cat's-eyes**[ for]**</sub> |
| L21 | **swan** 0.4099 ◦<br><sub>Black feathers**[ and]**</sub><br>**accordion** 0.4022<br><sub>The accordion is sometimes**[ nicknamed]**</sub><br>**yo-yo** 0.4020<br><sub>A famous yo-yo trick**[ called]**</sub> | **yo-yo** 0.2390<br><sub>A famous yo-yo trick**[ called]**</sub><br>**ukulele** 0.2276<br><sub>The name ukulele is often said to**[ mean]**</sub><br>**accordion** 0.2223<br><sub>The accordion is sometimes**[ nicknamed]**</sub> |
| L27 | **accordion** 0.5019<br><sub>The accordion is sometimes**[ nicknamed]**</sub><br>**yo-yo** 0.4993<br><sub>A famous yo-yo trick**[ called]**</sub><br>**flute** 0.4633<br><sub>A tiny flute**[ called]**</sub> | **yo-yo** 0.2427<br><sub>A famous yo-yo trick**[ called]**</sub><br>**xylophone** 0.2308<br><sub>The name xylophone comes from Greek words**[ meaning]**</sub><br>**accordion** 0.1856<br><sub>The accordion is sometimes**[ nicknamed]**</sub> |

</details>

<details><summary><b>"</b> <sub>token 78 · position 77 · id 330</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **banjo** 0.4531<br><sub>In bluegrass bands, the banjo plays alongside a fiddle and**[ a]**</sub><br>**chess** 0.4137<br><sub>Each chess player starts with sixteen pieces, including a king and**[ a]**</sub><br>**sofa** 0.3756<br><sub>Another name for a sofa is a couch or**[ a]**</sub> | **banjo** 0.2667<br><sub>In bluegrass bands, the banjo plays alongside a fiddle and**[ a]**</sub><br>**chess** 0.2316<br><sub>Each chess player starts with sixteen pieces, including a king and**[ a]**</sub><br>**sofa** 0.1934<br><sub>Another name for a sofa is a couch or**[ a]**</sub> |
| L14 | **tennis** 0.3579<br><sub>Scoring in tennis uses odd words like love, deuce,**[ and]**</sub><br>**sofa** 0.3574<br><sub>Another name for a sofa is a couch or**[ a]**</sub><br>**carrot** 0.3462<br><sub>A raw carrot crunches loudly, while**[ a]**</sub> | **tennis** 0.1675<br><sub>Scoring in tennis uses odd words like love, deuce,**[ and]**</sub><br>**sofa** 0.1553<br><sub>Another name for a sofa is a couch or**[ a]**</sub><br>**xylophone** 0.1448<br><sub>The name xylophone comes from Greek words meaning wood**[ and]**</sub> |
| L21 | **swan** 0.4156 ◦<br><sub>Black feathers**[ and]**</sub><br>**swan** 0.4001 ◦<br><sub>Black feathers and**[ a]**</sub><br>**robin** 0.3800 ◦<br><sub>Tilting its head,**[ the]**</sub> | **swan** 0.1466 ◦<br><sub>Black feathers**[ and]**</sub><br>**marbles** 0.1388<br><sub>Friends trade marbles at recess, swapping cat's-eyes**[ for]**</sub><br>**penguin** 0.1291 ◦<br><sub>Although it has wings,**[ a]**</sub> |
| L27 | **swan** 0.2236 ◦<br><sub>Black feathers**[ and]**</sub><br>**submarine** 0.2123 ◦<br><sub>A tall tower**[ called]**</sub><br>**swan** 0.2083 ◦<br><sub>Black feathers and**[ a]**</sub> | **swan** 0.1200 ◦<br><sub>Black feathers**[ and]**</sub><br>**submarine** 0.1004 ◦<br><sub>A tall tower**[ called]**</sub><br>**penguin** 0.0999 ◦<br><sub>Like a**[ tiny]**</sub> |

</details>

<details><summary><b>S</b> <sub>token 79 · position 78 · id 50</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **penguin** 0.4260 ◦<br><sub>On slippery ice, a**[ p]**</sub><br>**tambourine** 0.4231 ◦<br><sub>**[S]**</sub><br>**bicycle** 0.4231 ◦<br><sub>**[S]**</sub> | **grape** 0.3111 ◦<br><sub>**[S]**</sub><br>**tambourine** 0.3111 ◦<br><sub>**[S]**</sub><br>**bicycle** 0.3111 ◦<br><sub>**[S]**</sub> |
| L14 | **camel** 0.4449<br><sub>A camel has long legs, thick eyelashes, and one or two**[ h]**</sub><br>**tennis** 0.4358<br><sub>Scoring in tennis uses odd words like love,**[ de]**</sub><br>**tambourine** 0.4322<br><sub>In music class, the teacher hands each child a tambourine or a**[ sh]**</sub> | **grape** 0.2211 ◦<br><sub>**[S]**</sub><br>**tambourine** 0.2211 ◦<br><sub>**[S]**</sub><br>**bicycle** 0.2211 ◦<br><sub>**[S]**</sub> |
| L21 | **ambulance** 0.5377 ◦<br><sub>When the**[ s]**</sub><br>**tambourine** 0.4963 ◦<br><sub>**[S]**</sub><br>**bicycle** 0.4963 ◦<br><sub>**[S]**</sub> | **grape** 0.4399 ◦<br><sub>**[S]**</sub><br>**bicycle** 0.4399 ◦<br><sub>**[S]**</sub><br>**tambourine** 0.4399 ◦<br><sub>**[S]**</sub> |
| L27 | **ambulance** 0.3694 ◦<br><sub>When the**[ s]**</sub><br>**ambulance** 0.3634<br><sub>An ambulance has flashing red lights and a loud**[ s]**</sub><br>**bicycle** 0.3633 ◦<br><sub>**[S]**</sub> | **grape** 0.4148 ◦<br><sub>**[S]**</sub><br>**tambourine** 0.4148 ◦<br><sub>**[S]**</sub><br>**bicycle** 0.4148 ◦<br><sub>**[S]**</sub> |

</details>

<details><summary><b>pect</b> <sub>token 80 · position 79 · id 1002</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **pumpkin** 0.3821 ◦<br><sub>S**[co]**</sub><br>**flute** 0.3787<br><sub>A tiny flute called a**[ pic]**</sub><br>**yo-yo** 0.3744 ◦<br><sub>A**[str]**</sub> | **pumpkin** 0.1880 ◦<br><sub>S**[co]**</sub><br>**flute** 0.1871<br><sub>A tiny flute called a**[ pic]**</sub><br>**yo-yo** 0.1718 ◦<br><sub>A**[str]**</sub> |
| L14 | **pumpkin** 0.4033 ◦<br><sub>S**[co]**</sub><br>**grape** 0.3972 ◦<br><sub>S**[que]**</sub><br>**bicycle** 0.3972 ◦<br><sub>S**[que]**</sub> | **pumpkin** 0.2298 ◦<br><sub>S**[co]**</sub><br>**grape** 0.2156 ◦<br><sub>S**[que]**</sub><br>**bicycle** 0.2156 ◦<br><sub>S**[que]**</sub> |
| L21 | **pineapple** 0.2154<br><sub>In warm sunny fields, a pineapple grows in the middle of a**[ sp]**</sub><br>**grape** 0.2149 ◦<br><sub>S**[que]**</sub><br>**bicycle** 0.2149 ◦<br><sub>S**[que]**</sub> | **crayon** 0.1181 ◦<br><sub>**[Fact]**</sub><br>**pineapple** 0.1120<br><sub>In warm sunny fields, a pineapple grows in the middle of a**[ sp]**</sub><br>**bowling** 0.1119 ◦<br><sub>**[Special]**</sub> |
| L27 | **lamp** 0.2300<br><sub>Long before electricity, an oil lamp burned with a small**[ flick]**</sub><br>**archery** 0.1979 ◦<br><sub>Colorful rings circle the bull**[sey]**</sub><br>**archery** 0.1930<br><sub>Campers cheer when a friend's archery arrow lands near the bull**[sey]**</sub> | **lamp** 0.1612<br><sub>Long before electricity, an oil lamp burned with a small**[ flick]**</sub><br>**archery** 0.1105<br><sub>Campers cheer when a friend's archery arrow lands near the bull**[sey]**</sub><br>**yo-yo** 0.1064 ◦<br><sub>F**[lick]**</sub> |

</details>

<details><summary><b>er</b> <sub>token 81 · position 80 · id 261</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **tiger** 0.2873 ●<br><sub>Many sports teams pick the**[ tiger]**</sub><br>**eagle** 0.2869 ●<br><sub>Diving fast, the**[ eagle]**</sub><br>**carrot** 0.2782 ◦<br><sub>Thin roots like tiny whisk**[ers]**</sub> | **tiger** 0.1131 ●<br><sub>Many sports teams pick the**[ tiger]**</sub><br>**yo-yo** 0.1115<br><sub>A famous yo-yo trick called**[ walk]**</sub><br>**robot** 0.1072 ●<br><sub>A playwright first used the word**[ robot]**</sub> |
| L14 | **cello** 0.3088<br><sub>In a string quartet, the cello sits beside the viol**[a]**</sub><br>**swimming** 0.3035 ◦<br><sub>Breaststroke, backstroke, butterfly, and fre**[estyle]**</sub><br>**sofa** 0.2976<br><sub>Another name for a sofa is a couch or a set**[tee]**</sub> | **swimming** 0.1860 ◦<br><sub>Breaststroke, backstroke, butterfly, and fre**[estyle]**</sub><br>**swan** 0.1616<br><sub>A baby swan is called a cyg**[net]**</sub><br>**tambourine** 0.1613<br><sub>In music class, the teacher hands each child a tambourine or a sh**[aker]**</sub> |
| L21 | **sofa** 0.3828<br><sub>Another name for a sofa is a couch or a set**[tee]**</sub><br>**owl** 0.3676<br><sub>Baby owl chicks are called ow**[lets]**</sub><br>**hippo** 0.3569<br><sub>The name hippo comes from an old word meaning river**[ horse]**</sub> | **xylophone** 0.1799<br><sub>The name xylophone comes from Greek words meaning wood and**[ sound]**</sub><br>**penguin** 0.1556 ◦<br><sub>Like a tiny waiter in a tux**[edo]**</sub><br>**accordion** 0.1463<br><sub>The accordion is sometimes nicknamed the squeeze**[box]**</sub> |
| L27 | **koala** 0.3295<br><sub>Each young koala, called a jo**[ey]**</sub><br>**accordion** 0.3203<br><sub>The accordion is sometimes nicknamed the squeeze**[box]**</sub><br>**rocket** 0.3194 ◦<br><sub>With a mighty**[ roar]**</sub> | **koala** 0.1650<br><sub>Each young koala, called a jo**[ey]**</sub><br>**xylophone** 0.1299<br><sub>The name xylophone comes from Greek words meaning wood and**[ sound]**</sub><br>**sandcastle** 0.1246 ◦<br><sub>Brothers and**[ sisters]**</sub> |

</details>

<details><summary><b>,"</b> <sub>token 82 · position 81 · id 1359</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **koala** 0.4036<br><sub>Each young koala, called a joey**[,]**</sub><br>**giraffe** 0.3194<br><sub>In the wild, a giraffe wanders the dry plains and open woodlands of Africa**[.]**</sub><br>**gorilla** 0.3089 ◦<br><sub>Deep in the misty mountain forests of central Africa**[,]**</sub> | **koala** 0.2775<br><sub>Each young koala, called a joey**[,]**</sub><br>**violin** 0.1491 ◦<br><sub>Two curved openings shaped like the letter f**[ are]**</sub><br>**lamp** 0.1490<br><sub>A lamp has a base, a bulb, and a shade**[ that]**</sub> |
| L14 | **submarine** 0.3196<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**karate** 0.3038<br><sub>In a quiet practice hall, karate**[ students]**</sub><br>**gorilla** 0.2993<br><sub>Deep in the misty mountain forests of central Africa, a gorilla**[ family]**</sub> | **violin** 0.1507 ◦<br><sub>Two curved openings shaped like the letter f**[ are]**</sub><br>**seesaw** 0.1217 ◦<br><sub>Two**[ friends]**</sub><br>**accordion** 0.1210<br><sub>Inside an accordion are hundreds of tiny metal reeds**[ that]**</sub> |
| L21 | **submarine** 0.3186<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**soccer** 0.2923<br><sub>In giant stadiums, crowds of fans cheer as soccer**[ teams]**</sub><br>**karate** 0.2758<br><sub>In a quiet practice hall, karate**[ students]**</sub> | **submarine** 0.1565<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**chess** 0.1518 ◦<br><sub>In quiet parks, old**[ friends]**</sub><br>**seesaw** 0.1475 ◦<br><sub>Two**[ friends]**</sub> |
| L27 | **submarine** 0.2762<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**golf** 0.2270 ◦<br><sub>An astronaut**[ once]**</sub><br>**harmonica** 0.2270 ◦<br><sub>An astronaut**[ once]**</sub> | **submarine** 0.1993<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**chess** 0.1636 ◦<br><sub>In quiet parks, old**[ friends]**</sub><br>**volleyball** 0.1514 ◦<br><sub>On sandy beaches,**[ teams]**</sub> |

</details>

<details><summary><b>embarked</b> <sub>token 83 · position 82 · id 79120</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **bowling** 0.3564 ◦<br><sub>On rainy weekends, families**[ head]**</sub><br>**airplane** 0.3501 ◦<br><sub>Travelers**[ buckle]**</sub><br>**monkey** 0.3380<br><sub>A playful monkey**[ leaps]**</sub> | **karate** 0.2032<br><sub>In a quiet practice hall, karate students bow before they**[ begin]**</sub><br>**violin** 0.1755 ◦<br><sub>Young students often**[ begin]**</sub><br>**airplane** 0.1632 ◦<br><sub>Travelers**[ buckle]**</sub> |
| L14 | **cherry** 0.3315<br><sub>In spring, the cherry trees of Japan**[ burst]**</sub><br>**monkey** 0.3275<br><sub>A playful monkey**[ leaps]**</sub><br>**panda** 0.3194<br><sub>High in the misty mountains of China, a panda ro**[ams]**</sub> | **violin** 0.1691 ◦<br><sub>Young students often**[ begin]**</sub><br>**karate** 0.1639<br><sub>In a quiet practice hall, karate students bow before they**[ begin]**</sub><br>**puzzle** 0.1435 ◦<br><sub>Many people**[ start]**</sub> |
| L21 | **sandcastle** 0.3039 ◦<br><sub>Brothers and sisters team**[ up]**</sub><br>**rocket** 0.2817<br><sub>With a mighty roar, the rocket blasts**[ off]**</sub><br>**submarine** 0.2608<br><sub>Deep below the ocean waves, a submarine**[ travels]**</sub> | **sandcastle** 0.2131 ◦<br><sub>Brothers and sisters team**[ up]**</sub><br>**rocket** 0.1439<br><sub>With a mighty roar, the rocket blasts**[ off]**</sub><br>**checkers** 0.1425 ◦<br><sub>Twelve round, flat pieces of one color**[ belong]**</sub> |
| L27 | **sandcastle** 0.3960 ◦<br><sub>Brothers and sisters team**[ up]**</sub><br>**cherry** 0.3750 ◦<br><sub>Every spring, crowds**[ gather]**</sub><br>**lion** 0.3447<br><sub>A group of lion relatives**[ living]**</sub> | **sandcastle** 0.1614 ◦<br><sub>Brothers and sisters team**[ up]**</sub><br>**corn** 0.1503 ◦<br><sub>At summer cookouts, everyone gn**[aws]**</sub><br>**train** 0.1348 ◦<br><sub>Before**[ leaving]**</sub> |

</details>

<details><summary><b>on</b> <sub>token 84 · position 83 · id 389</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **airplane** 0.4309<br><sub>Travelers buckle their seatbelts before the airplane takes off on**[ a]**</sub><br>**airplane** 0.4264<br><sub>Travelers buckle their seatbelts before the airplane takes off**[ on]**</sub><br>**tractor** 0.4103<br><sub>An old farm tractor pulls families along on**[ a]**</sub> | **airplane** 0.2794<br><sub>Travelers buckle their seatbelts before the airplane takes off on**[ a]**</sub><br>**airplane** 0.2669<br><sub>Travelers buckle their seatbelts before the airplane takes off**[ on]**</sub><br>**karate** 0.2406<br><sub>In a quiet practice hall, karate students bow before they**[ begin]**</sub> |
| L14 | **tractor** 0.4208<br><sub>An old farm tractor pulls families along**[ on]**</sub><br>**canoe** 0.3973 ◦<br><sub>Two people paddle**[ on]**</sub><br>**truck** 0.3891<br><sub>Long-haul drivers steer a truck across the country**[ on]**</sub> | **karate** 0.1917<br><sub>In a quiet practice hall, karate students bow before they**[ begin]**</sub><br>**tractor** 0.1591<br><sub>An old farm tractor pulls families along**[ on]**</sub><br>**airplane** 0.1431<br><sub>Travelers buckle their seatbelts before the airplane takes off on**[ a]**</sub> |
| L21 | **truck** 0.3360<br><sub>Long-haul drivers steer a truck across the country**[ on]**</sub><br>**tractor** 0.3240<br><sub>An old farm tractor pulls families along**[ on]**</sub><br>**canoe** 0.3238 ◦<br><sub>Two people paddle**[ on]**</sub> | **sandcastle** 0.1797 ◦<br><sub>Brothers and sisters team**[ up]**</sub><br>**canoe** 0.1794 ◦<br><sub>Two people paddle**[ on]**</sub><br>**gorilla** 0.1556 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub> |
| L27 | **giraffe** 0.3366 ◦<br><sub>Two small knobby horns sit on top**[ of]**</sub><br>**giraffe** 0.3363 ◦<br><sub>Two small knobby horns sit**[ on]**</sub><br>**taxi** 0.3324 ◦<br><sub>The driver**[ of]**</sub> | **tractor** 0.1521<br><sub>An old farm tractor pulls families along**[ on]**</sub><br>**swan** 0.1381<br><sub>Among the reeds at the edge of the river, a swan**[ builds]**</sub><br>**marbles** 0.1355<br><sub>Grandpa teaches the kids to shoot marbles the way he did**[ as]**</sub> |

</details>

<details><summary><b>a</b> <sub>token 85 · position 84 · id 264</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **tractor** 0.6018<br><sub>An old farm tractor pulls families along on**[ a]**</sub><br>**airplane** 0.5781<br><sub>Travelers buckle their seatbelts before the airplane takes off on**[ a]**</sub><br>**bowling** 0.5177 ◦<br><sub>On rainy weekends, families head indoors for**[ a]**</sub> | **airplane** 0.3112<br><sub>Travelers buckle their seatbelts before the airplane takes off on**[ a]**</sub><br>**tractor** 0.2866<br><sub>An old farm tractor pulls families along on**[ a]**</sub><br>**gorilla** 0.1654 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub> |
| L14 | **drum** 0.5042<br><sub>Wooden sticks with rounded tips beat the drum in**[ a]**</sub><br>**tractor** 0.5034<br><sub>An old farm tractor pulls families along on**[ a]**</sub><br>**sofa** 0.4962<br><sub>On lazy afternoons, the sofa is the perfect spot for**[ a]**</sub> | **airplane** 0.1936<br><sub>Travelers buckle their seatbelts before the airplane takes off on**[ a]**</sub><br>**canoe** 0.1907<br><sub>With gentle strokes, the canoe slips silently across**[ the]**</sub><br>**violin** 0.1725<br><sub>As the bow glides across its strings, the violin sings**[ a]**</sub> |
| L21 | **airplane** 0.3683<br><sub>Travelers buckle their seatbelts before the airplane takes off on**[ a]**</sub><br>**airplane** 0.3600<br><sub>A large airplane can carry hundreds of passengers on**[ a]**</sub><br>**gorilla** 0.3507 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub> | **gorilla** 0.1800 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub><br>**panda** 0.1524 ◦<br><sub>High in the misty mountains of China,**[ a]**</sub><br>**sandcastle** 0.1522 ◦<br><sub>Brothers and sisters team**[ up]**</sub> |
| L27 | **volleyball** 0.2810<br><sub>Crowds cheer as the volleyball flies back and forth in**[ a]**</sub><br>**airplane** 0.2493<br><sub>A large airplane can carry hundreds of passengers on**[ a]**</sub><br>**airplane** 0.2491<br><sub>Travelers buckle their seatbelts before the airplane takes off on**[ a]**</sub> | **volleyball** 0.1708<br><sub>Crowds cheer as the volleyball flies back and forth in**[ a]**</sub><br>**gorilla** 0.1654 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub><br>**violin** 0.1323<br><sub>As the bow glides across its strings, the violin sings**[ a]**</sub> |

</details>

<details><summary><b>high</b> <sub>token 86 · position 85 · id 1579</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **shelf** 0.5563 ◦<br><sub>Grown-ups place breakable things on a**[ high]**</sub><br>**chair** 0.4959 ◦<br><sub>A tall**[ high]**</sub><br>**swimming** 0.4944 ◦<br><sub>Lifeguards watch from**[ high]**</sub> | **skiing** 0.3982 ◦<br><sub>**[High]**</sub><br>**airplane** 0.3982 ◦<br><sub>**[High]**</sub><br>**panda** 0.3982 ◦<br><sub>**[High]**</sub> |
| L14 | **chair** 0.5810 ◦<br><sub>A tall**[ high]**</sub><br>**swimming** 0.5666 ◦<br><sub>Lifeguards watch from**[ high]**</sub><br>**shelf** 0.5139 ◦<br><sub>Grown-ups place breakable things on a**[ high]**</sub> | **skiing** 0.4959 ◦<br><sub>**[High]**</sub><br>**airplane** 0.4959 ◦<br><sub>**[High]**</sub><br>**panda** 0.4959 ◦<br><sub>**[High]**</sub> |
| L21 | **chair** 0.4907 ◦<br><sub>A tall**[ high]**</sub><br>**monkey** 0.4292<br><sub>A playful monkey leaps from branch to branch**[ high]**</sub><br>**owl** 0.4254<br><sub>Barns on quiet farms often shelter an owl**[ high]**</sub> | **skiing** 0.4978 ◦<br><sub>**[High]**</sub><br>**airplane** 0.4978 ◦<br><sub>**[High]**</sub><br>**panda** 0.4978 ◦<br><sub>**[High]**</sub> |
| L27 | **chair** 0.3744 ◦<br><sub>A tall**[ high]**</sub><br>**airplane** 0.3274 ◦<br><sub>**[High]**</sub><br>**skiing** 0.3274 ◦<br><sub>**[High]**</sub> | **chair** 0.3691 ◦<br><sub>A tall**[ high]**</sub><br>**panda** 0.3636 ◦<br><sub>**[High]**</sub><br>**skiing** 0.3636 ◦<br><sub>**[High]**</sub> |

</details>

<details><summary><b>-st</b> <sub>token 87 · position 86 · id 5594</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **baseball** 0.5114<br><sub>A leather glove helps a baseball fielder catch a fast**[-f]**</sub><br>**potato** 0.4936<br><sub>Under the thin skin, a potato is pale and**[ st]**</sub><br>**flute** 0.4748<br><sub>On quiet mountain hillsides, shepherds once played a wooden flute to their**[ f]**</sub> | **baseball** 0.3204<br><sub>A leather glove helps a baseball fielder catch a fast**[-f]**</sub><br>**potato** 0.2990<br><sub>Under the thin skin, a potato is pale and**[ st]**</sub><br>**flute** 0.2559<br><sub>On quiet mountain hillsides, shepherds once played a wooden flute to their**[ f]**</sub> |
| L14 | **baseball** 0.4329<br><sub>A leather glove helps a baseball fielder catch a fast**[-f]**</sub><br>**puzzle** 0.4068 ◦<br><sub>Grandma keeps a half**[-f]**</sub><br>**basketball** 0.4045<br><sub>Fans leap up when a basketball star slam**[-d]**</sub> | **baseball** 0.3384<br><sub>A leather glove helps a baseball fielder catch a fast**[-f]**</sub><br>**puzzle** 0.2690 ◦<br><sub>Grandma keeps a half**[-f]**</sub><br>**truck** 0.2380 ◦<br><sub>Drivers of a long**[-h]**</sub> |
| L21 | **tractor** 0.5382<br><sub>Slow but mighty, the tractor drags**[ st]**</sub><br>**potato** 0.5375<br><sub>Under the thin skin, a potato is pale and**[ st]**</sub><br>**scooter** 0.4889<br><sub>Along the boardwalk, a scooter zips past people**[ st]**</sub> | **potato** 0.5250<br><sub>Under the thin skin, a potato is pale and**[ st]**</sub><br>**tractor** 0.5148<br><sub>Slow but mighty, the tractor drags**[ st]**</sub><br>**scooter** 0.4650<br><sub>Along the boardwalk, a scooter zips past people**[ st]**</sub> |
| L27 | **potato** 0.3649<br><sub>Under the thin skin, a potato is pale and**[ st]**</sub><br>**tractor** 0.3451<br><sub>Slow but mighty, the tractor drags**[ st]**</sub><br>**scooter** 0.3404<br><sub>Along the boardwalk, a scooter zips past people**[ st]**</sub> | **potato** 0.3281<br><sub>Under the thin skin, a potato is pale and**[ st]**</sub><br>**tractor** 0.3239<br><sub>Slow but mighty, the tractor drags**[ st]**</sub><br>**motorcycle** 0.2942 ◦<br><sub>**[St]**</sub> |

</details>

<details><summary><b>akes</b> <sub>token 88 · position 87 · id 2094</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **chair** 0.3510 ◦<br><sub>Kings once sat on a**[ fancy]**</sub><br>**doll** 0.3442 ◦<br><sub>Grandmothers often pass down a tre**[asured]**</sub><br>**banjo** 0.3411<br><sub>On a front porch in the countryside, an old banjo plays a**[ lively]**</sub> | **truck** 0.2095 ◦<br><sub>Long-h**[aul]**</sub><br>**truck** 0.1724 ◦<br><sub>Drivers of a long-h**[aul]**</sub><br>**surfing** 0.1557 ◦<br><sub>Some big**[-wave]**</sub> |
| L14 | **truck** 0.3665 ◦<br><sub>Drivers of a long-h**[aul]**</sub><br>**banjo** 0.3589<br><sub>On a front porch in the countryside, an old banjo plays a**[ lively]**</sub><br>**truck** 0.3582 ◦<br><sub>Long-h**[aul]**</sub> | **truck** 0.2170 ◦<br><sub>Long-h**[aul]**</sub><br>**truck** 0.2113 ◦<br><sub>Drivers of a long-h**[aul]**</sub><br>**banjo** 0.1703<br><sub>On a front porch in the countryside, an old banjo plays a**[ lively]**</sub> |
| L21 | **airplane** 0.2686<br><sub>A large airplane can carry hundreds of passengers on a**[ single]**</sub><br>**saxophone** 0.2562 ◦<br><sub>On late**[-night]**</sub><br>**airplane** 0.2533<br><sub>A large airplane can carry hundreds of passengers on**[ a]**</sub> | **saxophone** 0.1601 ◦<br><sub>On late**[-night]**</sub><br>**swan** 0.1553 ◦<br><sub>In a**[ famous]**</sub><br>**harp** 0.1533 ◦<br><sub>In a**[ grand]**</sub> |
| L27 | **harp** 0.2680 ◦<br><sub>In a**[ grand]**</sub><br>**canoe** 0.2564 ◦<br><sub>On a**[ quiet]**</sub><br>**boat** 0.2492 ◦<br><sub>On a**[ calm]**</sub> | **harp** 0.1565 ◦<br><sub>In a**[ grand]**</sub><br>**sandcastle** 0.1338 ◦<br><sub>Brothers and sisters team**[ up]**</sub><br>**motorcycle** 0.1289 ◦<br><sub>Police officers patrol the highway on**[ a]**</sub> |

</details>

<details><summary><b>mission</b> <sub>token 89 · position 88 · id 9131</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **ukulele** 0.3850<br><sub>A ukulele is light enough to carry in a backpack on any**[ trip]**</sub><br>**bus** 0.3845 ◦<br><sub>On a field**[ trip]**</sub><br>**airplane** 0.3677<br><sub>A large airplane can carry hundreds of passengers on a single**[ trip]**</sub> | **bus** 0.2074 ◦<br><sub>On a field**[ trip]**</sub><br>**ambulance** 0.1884<br><sub>At the fire station, an ambulance waits ready for the next**[ call]**</sub><br>**bus** 0.1644 ◦<br><sub>On a field trip**[,]**</sub> |
| L14 | **bus** 0.4020 ◦<br><sub>On a field**[ trip]**</sub><br>**sofa** 0.3954<br><sub>The family cuddles together on the sofa to watch a**[ movie]**</sub><br>**bus** 0.3792<br><sub>A city bus follows the same**[ route]**</sub> | **bus** 0.2110 ◦<br><sub>On a field**[ trip]**</sub><br>**ukulele** 0.1550<br><sub>A ukulele is light enough to carry in a backpack on any**[ trip]**</sub><br>**bus** 0.1511<br><sub>A city bus follows the same**[ route]**</sub> |
| L21 | **bus** 0.3151 ◦<br><sub>On a field**[ trip]**</sub><br>**checkers** 0.2698<br><sub>In cozy game cafes, friends sip cocoa over a long checkers**[ match]**</sub><br>**submarine** 0.2563<br><sub>At the naval base, a submarine rests at the pier between long voy**[ages]**</sub> | **bus** 0.2178 ◦<br><sub>On a field**[ trip]**</sub><br>**sandcastle** 0.1698 ◦<br><sub>Brothers and sisters team**[ up]**</sub><br>**rhino** 0.1526 ◦<br><sub>Many school**[ projects]**</sub> |
| L27 | **bus** 0.4137 ◦<br><sub>On a field**[ trip]**</sub><br>**sandcastle** 0.3797 ◦<br><sub>Brothers and sisters team**[ up]**</sub><br>**cherry** 0.3380 ◦<br><sub>Every spring, crowds**[ gather]**</sub> | **bus** 0.2105 ◦<br><sub>On a field**[ trip]**</sub><br>**sandcastle** 0.1723 ◦<br><sub>Brothers and sisters team**[ up]**</sub><br>**submarine** 0.1367<br><sub>At the naval base, a submarine rests at the pier between long voy**[ages]**</sub> |

</details>

<details><summary><b>to</b> <sub>token 90 · position 89 · id 311</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **penguin** 0.4969<br><sub>A hungry penguin dives deep into the sea**[ to]**</sub><br>**sandcastle** 0.4897 ◦<br><sub>Brothers and sisters team up**[ to]**</sub><br>**cherry** 0.4581 ◦<br><sub>Every spring, crowds gather in parks**[ to]**</sub> | **sandcastle** 0.3046 ◦<br><sub>Brothers and sisters team up**[ to]**</sub><br>**penguin** 0.2984<br><sub>A hungry penguin dives deep into the sea**[ to]**</sub><br>**badminton** 0.2678 ◦<br><sub>Light rackets with thin strings are used**[ to]**</sub> |
| L14 | **penguin** 0.4723<br><sub>A hungry penguin dives deep into the sea**[ to]**</sub><br>**sandcastle** 0.4652 ◦<br><sub>Brothers and sisters team up**[ to]**</sub><br>**tractor** 0.4477 ◦<br><sub>A farmer climbs a ladder**[ to]**</sub> | **sandcastle** 0.2594 ◦<br><sub>Brothers and sisters team up**[ to]**</sub><br>**flamingo** 0.2386 ◦<br><sub>Young dancers try**[ to]**</sub><br>**tractor** 0.2113 ◦<br><sub>A farmer climbs a ladder**[ to]**</sub> |
| L21 | **sandcastle** 0.4085 ◦<br><sub>Brothers and sisters team up**[ to]**</sub><br>**penguin** 0.3701<br><sub>A hungry penguin dives deep into the sea**[ to]**</sub><br>**flamingo** 0.3623 ◦<br><sub>Young dancers try**[ to]**</sub> | **sandcastle** 0.2995 ◦<br><sub>Brothers and sisters team up**[ to]**</sub><br>**flamingo** 0.2243 ◦<br><sub>Young dancers try**[ to]**</sub><br>**penguin** 0.1832<br><sub>A hungry penguin dives deep into the sea**[ to]**</sub> |
| L27 | **sandcastle** 0.3667 ◦<br><sub>Brothers and sisters team up**[ to]**</sub><br>**penguin** 0.3237<br><sub>A hungry penguin dives deep into the sea**[ to]**</sub><br>**helicopter** 0.3155<br><sub>Firefighters use a helicopter**[ to]**</sub> | **sandcastle** 0.2367 ◦<br><sub>Brothers and sisters team up**[ to]**</sub><br>**flamingo** 0.1446 ◦<br><sub>Young dancers try**[ to]**</sub><br>**helicopter** 0.1419<br><sub>Firefighters use a helicopter**[ to]**</sub> |

</details>

<details><summary><b>infiltr</b> <sub>token 91 · position 90 · id 43364</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **monkey** 0.3263<br><sub>Nimble hands and a curious face help a monkey**[ explore]**</sub><br>**parrot** 0.3171<br><sub>A parrot uses its beak like a third foot when it**[ climbs]**</sub><br>**penguin** 0.3048<br><sub>Short stiff wings help the penguin glide**[ through]**</sub> | **monkey** 0.1472<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub><br>**saxophone** 0.1419 ◦<br><sub>A thin wooden reed**[ vibr]**</sub><br>**lion** 0.1414<br><sub>The sandy golden fur of a lion blends**[ in]**</sub> |
| L14 | **rocket** 0.3647<br><sub>Far above the sky, a rocket carries satellites**[ into]**</sub><br>**monkey** 0.3617<br><sub>Nimble hands and a curious face help a monkey**[ explore]**</sub><br>**parrot** 0.3569<br><sub>A parrot uses its beak like a third foot when it**[ climbs]**</sub> | **lion** 0.1653<br><sub>The sandy golden fur of a lion blends**[ in]**</sub><br>**submarine** 0.1552<br><sub>A submarine uses sound waves called sonar to find its way**[ underwater]**</sub><br>**monkey** 0.1529<br><sub>Nimble hands and a curious face help a monkey**[ explore]**</sub> |
| L21 | **monkey** 0.3854<br><sub>Nimble hands and a curious face help a monkey**[ explore]**</sub><br>**submarine** 0.3643<br><sub>A submarine uses sound waves called sonar to find its way**[ underwater]**</sub><br>**basketball** 0.3612 ◦<br><sub>A teacher**[ invented]**</sub> | **saxophone** 0.1906 ◦<br><sub>A thin wooden reed**[ vibr]**</sub><br>**boat** 0.1572 ◦<br><sub>Expl**[or]**</sub><br>**truck** 0.1534<br><sub>A garbage truck lifts the bins and**[ empt]**</sub> |
| L27 | **saxophone** 0.3317 ◦<br><sub>A thin wooden reed**[ vibr]**</sub><br>**basketball** 0.3256 ◦<br><sub>In school gyms, sneakers**[ sque]**</sub><br>**banana** 0.2972<br><sub>At the grocery store, a green banana waits a few days to**[ rip]**</sub> | **saxophone** 0.2464 ◦<br><sub>A thin wooden reed**[ vibr]**</sub><br>**basketball** 0.1870 ◦<br><sub>In school gyms, sneakers**[ sque]**</sub><br>**trampoline** 0.1612<br><sub>The first trampoline was inspired by the safety nets used by circus ac**[rob]**</sub> |

</details>

<details><summary><b>ate</b> <sub>token 92 · position 91 · id 349</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **monkey** 0.3829<br><sub>Nimble hands and a curious face help a monkey**[ explore]**</sub><br>**motorcycle** 0.3629 ◦<br><sub>Police officers patrol**[ the]**</sub><br>**submarine** 0.3583<br><sub>A tiny research submarine can carry scientists to**[ the]**</sub> | **monkey** 0.1603<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub><br>**shelf** 0.1375 ◦<br><sub>Dad needed a ladder to**[ reach]**</sub><br>**crayon** 0.1288<br><sub>Toddlers grip a fat crayon in their fist to scri**[bble]**</sub> |
| L14 | **penguin** 0.4093<br><sub>A hungry penguin dives deep**[ into]**</sub><br>**penguin** 0.3976<br><sub>A hungry penguin dives deep into**[ the]**</sub><br>**motorcycle** 0.3947 ◦<br><sub>Police officers patrol**[ the]**</sub> | **motorcycle** 0.1610 ◦<br><sub>Police officers patrol**[ the]**</sub><br>**monkey** 0.1573<br><sub>Nimble hands and a curious face help a monkey**[ explore]**</sub><br>**penguin** 0.1522<br><sub>A hungry penguin dives deep**[ into]**</sub> |
| L21 | **helicopter** 0.3026 ◦<br><sub>On the roof**[ of]**</sub><br>**penguin** 0.2932<br><sub>A hungry penguin dives deep**[ into]**</sub><br>**gymnastics** 0.2897 ◦<br><sub>Soft blue mats cover the floor**[ of]**</sub> | **monkey** 0.1553<br><sub>Nimble hands and a curious face help a monkey**[ explore]**</sub><br>**piano** 0.1500 ◦<br><sub>Inside**[ a]**</sub><br>**accordion** 0.1449 ◦<br><sub>Inside**[ an]**</sub> |
| L27 | **helicopter** 0.3098 ◦<br><sub>On the roof**[ of]**</sub><br>**gymnastics** 0.2992 ◦<br><sub>Soft blue mats cover the floor**[ of]**</sub><br>**swan** 0.2952 ◦<br><sub>Among the reeds at the edge**[ of]**</sub> | **airplane** 0.1320 ◦<br><sub>High above the clouds**[,]**</sub><br>**submarine** 0.1143 ◦<br><sub>A tall tower**[ called]**</sub><br>**owl** 0.1046 ◦<br><sub>Deep in the forest**[,]**</sub> |

</details>

<details><summary><b>a</b> <sub>token 93 · position 92 · id 264</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **panda** 0.5884 ◦<br><sub>Crowds line up for hours to watch**[ a]**</sub><br>**rocket** 0.5760 ◦<br><sub>Crowds gather on the beach to watch**[ a]**</sub><br>**potato** 0.5611<br><sub>Deep in the dirt, a potato grows on the roots of**[ a]**</sub> | **shelf** 0.2068 ◦<br><sub>Dad needed a ladder to reach**[ the]**</sub><br>**shelf** 0.2055<br><sub>Dad needed a ladder to reach the top shelf of**[ the]**</sub><br>**panda** 0.2022 ◦<br><sub>Crowds line up for hours to watch**[ a]**</sub> |
| L14 | **owl** 0.5347<br><sub>Deep in the forest, an owl rests in**[ a]**</sub><br>**drum** 0.5335<br><sub>Wooden sticks with rounded tips beat the drum in**[ a]**</sub><br>**canoe** 0.5137<br><sub>With gentle strokes, the canoe slips silently across**[ the]**</sub> | **saxophone** 0.1887<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**baseball** 0.1850<br><sub>A leather glove helps a baseball fielder catch**[ a]**</sub><br>**drum** 0.1753<br><sub>Wooden sticks with rounded tips beat the drum in**[ a]**</sub> |
| L21 | **penguin** 0.3850 ◦<br><sub>Like a tiny waiter in**[ a]**</sub><br>**gorilla** 0.3786 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub><br>**submarine** 0.3770 ◦<br><sub>Deep below the ocean waves,**[ a]**</sub> | **gorilla** 0.2172 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub><br>**panda** 0.1972 ◦<br><sub>High in the misty mountains of China,**[ a]**</sub><br>**penguin** 0.1947 ◦<br><sub>Like a tiny waiter in**[ a]**</sub> |
| L27 | **panda** 0.2808 ◦<br><sub>High in the misty mountains of China,**[ a]**</sub><br>**gorilla** 0.2805 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub><br>**submarine** 0.2791 ◦<br><sub>Deep below the ocean waves,**[ a]**</sub> | **piano** 0.1980 ◦<br><sub>Inside**[ a]**</sub><br>**gorilla** 0.1916 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub><br>**panda** 0.1764 ◦<br><sub>High in the misty mountains of China,**[ a]**</sub> |

</details>

<details><summary><b>heavily</b> <sub>token 94 · position 93 · id 17345</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **motorcycle** 0.4418 ◦<br><sub>In**[ heavy]**</sub><br>**truck** 0.4414 ◦<br><sub>A**[ heavy]**</sub><br>**taxi** 0.4381 ◦<br><sub>Travelers with**[ heavy]**</sub> | **motorcycle** 0.2413 ◦<br><sub>In**[ heavy]**</sub><br>**truck** 0.2297 ◦<br><sub>A**[ heavy]**</sub><br>**rhino** 0.2245 ◦<br><sub>The**[ heavy]**</sub> |
| L14 | **motorcycle** 0.4019 ◦<br><sub>In**[ heavy]**</sub><br>**rhino** 0.3869 ◦<br><sub>The**[ heavy]**</sub><br>**taxi** 0.3837 ◦<br><sub>Travelers with**[ heavy]**</sub> | **motorcycle** 0.2649 ◦<br><sub>In**[ heavy]**</sub><br>**rhino** 0.2543 ◦<br><sub>The**[ heavy]**</sub><br>**truck** 0.2487 ◦<br><sub>A**[ heavy]**</sub> |
| L21 | **motorcycle** 0.3022 ◦<br><sub>In**[ heavy]**</sub><br>**rhino** 0.2960 ◦<br><sub>The**[ heavy]**</sub><br>**truck** 0.2856 ◦<br><sub>A**[ heavy]**</sub> | **rhino** 0.2468 ◦<br><sub>The**[ heavy]**</sub><br>**motorcycle** 0.2446 ◦<br><sub>In**[ heavy]**</sub><br>**truck** 0.2335 ◦<br><sub>A**[ heavy]**</sub> |
| L27 | **rhino** 0.2722 ◦<br><sub>The**[ heavy]**</sub><br>**motorcycle** 0.2689 ◦<br><sub>In**[ heavy]**</sub><br>**sandcastle** 0.2646<br><sub>The tallest sandcastle**[ ever]**</sub> | **rhino** 0.1663 ◦<br><sub>The**[ heavy]**</sub><br>**motorcycle** 0.1577 ◦<br><sub>In**[ heavy]**</sub><br>**truck** 0.1481 ◦<br><sub>A**[ heavy]**</sub> |

</details>

<details><summary><b>guarded</b> <sub>token 95 · position 94 · id 64263</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **ostrich** 0.3702<br><sub>On some farms, an ostrich wanders a large**[ fenced]**</sub><br>**violin** 0.3474 ◦<br><sub>On a**[ busy]**</sub><br>**tennis** 0.3312<br><sub>At the park, two public tennis courts sit behind a tall**[ fence]**</sub> | **ostrich** 0.1998<br><sub>On some farms, an ostrich wanders a large**[ fenced]**</sub><br>**tennis** 0.1754<br><sub>At the park, two public tennis courts sit behind a tall**[ fence]**</sub><br>**baseball** 0.1469<br><sub>A leather glove helps a baseball fielder catch a fast-f**[lying]**</sub> |
| L14 | **ostrich** 0.4107<br><sub>On some farms, an ostrich wanders a large**[ fenced]**</sub><br>**violin** 0.3505 ◦<br><sub>On a**[ busy]**</sub><br>**piano** 0.3500 ◦<br><sub>Inside a**[ grand]**</sub> | **ostrich** 0.1725<br><sub>On some farms, an ostrich wanders a large**[ fenced]**</sub><br>**baseball** 0.1331<br><sub>A leather glove helps a baseball fielder catch a fast-f**[lying]**</sub><br>**parrot** 0.1322<br><sub>With its strong beak, the parrot cracks open**[ hard]**</sub> |
| L21 | **piano** 0.3100 ◦<br><sub>Inside a**[ grand]**</sub><br>**trampoline** 0.2877 ◦<br><sub>A tall safety net circles**[ the]**</sub><br>**penguin** 0.2805 ◦<br><sub>Like a tiny waiter in**[ a]**</sub> | **piano** 0.1741 ◦<br><sub>Inside a**[ grand]**</sub><br>**saxophone** 0.1622<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**penguin** 0.1513 ◦<br><sub>Like a tiny waiter in**[ a]**</sub> |
| L27 | **piano** 0.2401 ◦<br><sub>Inside a**[ grand]**</sub><br>**sandcastle** 0.2105<br><sub>The tallest sandcastle ever built rose higher than a four**[-story]**</sub><br>**surfing** 0.2084<br><sub>Some big-wave surfing records involve waves taller than a ten**[-story]**</sub> | **piano** 0.1687 ◦<br><sub>Inside a**[ grand]**</sub><br>**piano** 0.1662 ◦<br><sub>Inside**[ a]**</sub><br>**van** 0.1447 ◦<br><sub>The sliding door of**[ the]**</sub> |

</details>

<details><summary><b>facility</b> <sub>token 96 · position 95 · id 12764</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **helicopter** 0.5292 ◦<br><sub>On the roof of the**[ hospital]**</sub><br>**robot** 0.4904<br><sub>Some robot helpers in**[ hospitals]**</sub><br>**submarine** 0.4786 ◦<br><sub>At the naval**[ base]**</sub> | **submarine** 0.2000 ◦<br><sub>At the naval**[ base]**</sub><br>**crayon** 0.1919 ◦<br><sub>Fact**[ories]**</sub><br>**ambulance** 0.1875<br><sub>Outside the emergency room, an ambulance parks beside the wide**[ hospital]**</sub> |
| L14 | **ostrich** 0.4457<br><sub>On some farms, an ostrich wanders a large fenced**[ field]**</sub><br>**helicopter** 0.4139 ◦<br><sub>On the roof of the**[ hospital]**</sub><br>**eagle** 0.4107<br><sub>Bird watchers use binoculars to follow an eagle circling over the**[ valley]**</sub> | **crayon** 0.1678 ◦<br><sub>Fact**[ories]**</sub><br>**giraffe** 0.1590 ◦<br><sub>Visitors can climb a**[ platform]**</sub><br>**submarine** 0.1461 ◦<br><sub>At the naval**[ base]**</sub> |
| L21 | **panda** 0.3108<br><sub>High in the misty mountains of China, a panda roams cool bamboo**[ forests]**</sub><br>**ostrich** 0.3033<br><sub>On some farms, an ostrich wanders a large fenced**[ field]**</sub><br>**tractor** 0.3007<br><sub>Slow but mighty, the tractor drags stumps and rocks out of new farm**[ fields]**</sub> | **giraffe** 0.1883 ◦<br><sub>Visitors can climb a**[ platform]**</sub><br>**panda** 0.1668<br><sub>High in the misty mountains of China, a panda roams cool bamboo**[ forests]**</sub><br>**crayon** 0.1501 ◦<br><sub>Fact**[ories]**</sub> |
| L27 | **panda** 0.3665<br><sub>High in the misty mountains of China, a panda roams cool bamboo**[ forests]**</sub><br>**gorilla** 0.3463 ◦<br><sub>Deep in the misty mountain**[ forests]**</sub><br>**harp** 0.3438 ◦<br><sub>In a grand concert**[ hall]**</sub> | **panda** 0.1836<br><sub>High in the misty mountains of China, a panda roams cool bamboo**[ forests]**</sub><br>**crayon** 0.1383 ◦<br><sub>Fact**[ories]**</sub><br>**karate** 0.1325 ◦<br><sub>Strong kicks, quick blocks**[,]**</sub> |

</details>

<details><summary><b>and</b> <sub>token 97 · position 96 · id 323</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **submarine** 0.5082<br><sub>Museum visitors can climb inside a real submarine**[ and]**</sub><br>**giraffe** 0.4956 ◦<br><sub>Visitors can climb a platform**[ and]**</sub><br>**giraffe** 0.4704<br><sub>In the wild, a giraffe wanders the dry plains**[ and]**</sub> | **submarine** 0.2749<br><sub>Museum visitors can climb inside a real submarine**[ and]**</sub><br>**giraffe** 0.2722 ◦<br><sub>Visitors can climb a platform**[ and]**</sub><br>**harmonica** 0.2240<br><sub>An astronaut once carried a harmonica into space**[ and]**</sub> |
| L14 | **penguin** 0.4754<br><sub>A hungry penguin dives deep into the sea**[ to]**</sub><br>**rocket** 0.4389<br><sub>With a mighty roar, the rocket blasts off**[ and]**</sub><br>**boat** 0.4347 ◦<br><sub>Tall white sails catch the wind**[ and]**</sub> | **penguin** 0.1995<br><sub>A hungry penguin dives deep into the sea**[ to]**</sub><br>**yo-yo** 0.1670<br><sub>Astronauts have taken a yo-yo into space**[ to]**</sub><br>**boat** 0.1538 ◦<br><sub>Tall white sails catch the wind**[ and]**</sub> |
| L21 | **penguin** 0.3614<br><sub>A hungry penguin dives deep into the sea**[ to]**</sub><br>**baseball** 0.3076 ◦<br><sub>Fans hold out gloves hoping**[ to]**</sub><br>**sandcastle** 0.3005 ◦<br><sub>Brothers and sisters team up**[ to]**</sub> | **penguin** 0.2182<br><sub>A hungry penguin dives deep into the sea**[ to]**</sub><br>**sandcastle** 0.2006 ◦<br><sub>Brothers and sisters team up**[ to]**</sub><br>**baseball** 0.1913 ◦<br><sub>Fans hold out gloves hoping**[ to]**</sub> |
| L27 | **penguin** 0.3309<br><sub>A hungry penguin dives deep into the sea**[ to]**</sub><br>**sandcastle** 0.3011 ◦<br><sub>Brothers and sisters team up**[ to]**</sub><br>**baseball** 0.2949 ◦<br><sub>Fans hold out gloves hoping**[ to]**</sub> | **penguin** 0.1778<br><sub>A hungry penguin dives deep into the sea**[ to]**</sub><br>**sandcastle** 0.1603 ◦<br><sub>Brothers and sisters team up**[ to]**</sub><br>**baseball** 0.1437 ◦<br><sub>Fans hold out gloves hoping**[ to]**</sub> |

</details>

<details><summary><b>retrieve</b> <sub>token 98 · position 97 · id 17622</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **tennis** 0.4405 ◦<br><sub>Ball kids run onto the court to**[ fetch]**</sub><br>**penguin** 0.3923<br><sub>A hungry penguin dives deep into the sea to**[ catch]**</sub><br>**bus** 0.3583<br><sub>Each morning the bus travels along country roads to**[ collect]**</sub> | **tennis** 0.2728 ◦<br><sub>Ball kids run onto the court to**[ fetch]**</sub><br>**bus** 0.1849<br><sub>Each morning the bus travels along country roads to**[ collect]**</sub><br>**monkey** 0.1811<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub> |
| L14 | **penguin** 0.4351<br><sub>A hungry penguin dives deep into the sea to**[ catch]**</sub><br>**baseball** 0.4067<br><sub>A leather glove helps a baseball fielder**[ catch]**</sub><br>**monkey** 0.3907<br><sub>A clever monkey can use a stick as a tool to**[ reach]**</sub> | **tennis** 0.2011 ◦<br><sub>Ball kids run onto the court to**[ fetch]**</sub><br>**monkey** 0.1762<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub><br>**shelf** 0.1749 ◦<br><sub>Dad needed a ladder to**[ reach]**</sub> |
| L21 | **rocket** 0.2304<br><sub>Far above the sky, a rocket**[ carries]**</sub><br>**monkey** 0.2281<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub><br>**penguin** 0.2089<br><sub>A hungry penguin dives deep into the sea to**[ catch]**</sub> | **monkey** 0.1809<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub><br>**gorilla** 0.1569 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub><br>**panda** 0.1452 ◦<br><sub>High in the misty mountains of China,**[ a]**</sub> |
| L27 | **rocket** 0.2197<br><sub>Far above the sky, a rocket**[ carries]**</sub><br>**penguin** 0.1915<br><sub>A hungry penguin dives deep into the sea to**[ catch]**</sub><br>**lamp** 0.1863<br><sub>On the desk, a small lamp shines**[ on]**</sub> | **rocket** 0.1359<br><sub>Far above the sky, a rocket**[ carries]**</sub><br>**gorilla** 0.1341 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub><br>**monkey** 0.1300<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub> |

</details>

<details><summary><b>a</b> <sub>token 99 · position 98 · id 264</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **rocket** 0.5371 ◦<br><sub>Crowds gather on the beach to watch**[ a]**</sub><br>**eagle** 0.5322<br><sub>Diving fast, the eagle snatches**[ a]**</sub><br>**panda** 0.5239 ◦<br><sub>Crowds line up for hours to watch**[ a]**</sub> | **harmonica** 0.1945<br><sub>An astronaut once carried a harmonica into space and played**[ a]**</sub><br>**shelf** 0.1916 ◦<br><sub>Dad needed a ladder to reach**[ the]**</sub><br>**van** 0.1888<br><sub>In the school parking lot, a van waits to carry**[ the]**</sub> |
| L14 | **baseball** 0.5407<br><sub>A leather glove helps a baseball fielder catch**[ a]**</sub><br>**eagle** 0.5054<br><sub>Diving fast, the eagle snatches**[ a]**</sub><br>**rocket** 0.4966 ◦<br><sub>Crowds gather on the beach to watch**[ a]**</sub> | **baseball** 0.2283<br><sub>A leather glove helps a baseball fielder catch**[ a]**</sub><br>**sofa** 0.1596<br><sub>The family cuddles together on the sofa to watch**[ a]**</sub><br>**eagle** 0.1591<br><sub>Diving fast, the eagle snatches**[ a]**</sub> |
| L21 | **gorilla** 0.3385 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub><br>**submarine** 0.3382 ◦<br><sub>Deep below the ocean waves,**[ a]**</sub><br>**panda** 0.3293 ◦<br><sub>High in the misty mountains of China,**[ a]**</sub> | **gorilla** 0.2178 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub><br>**panda** 0.1874 ◦<br><sub>High in the misty mountains of China,**[ a]**</sub><br>**submarine** 0.1605 ◦<br><sub>Deep below the ocean waves,**[ a]**</sub> |
| L27 | **submarine** 0.2829 ◦<br><sub>Deep below the ocean waves,**[ a]**</sub><br>**gorilla** 0.2800 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub><br>**harmonica** 0.2687 ◦<br><sub>An astronaut once carried**[ a]**</sub> | **gorilla** 0.1941 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub><br>**submarine** 0.1536 ◦<br><sub>Deep below the ocean waves,**[ a]**</sub><br>**strawberry** 0.1470 ◦<br><sub>Scientists say**[ a]**</sub> |

</details>

<details><summary><b>top</b> <sub>token 100 · position 99 · id 1948</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **doll** 0.3461 ◦<br><sub>Grandmothers often pass down a tre**[asured]**</sub><br>**doll** 0.3446 ◦<br><sub>On sleepovers, a friend often brings a**[ favorite]**</sub><br>**baseball** 0.3336<br><sub>A leather glove helps a baseball fielder catch a**[ fast]**</sub> | **doll** 0.1696 ◦<br><sub>On sleepovers, a friend often brings a**[ favorite]**</sub><br>**swimming** 0.1685 ◦<br><sub>Turning the head to breathe is a**[ key]**</sub><br>**doll** 0.1600 ◦<br><sub>Grandmothers often pass down a tre**[asured]**</sub> |
| L14 | **sandcastle** 0.4282 ◦<br><sub>Small shells and seaweed flags decorate the**[ top]**</sub><br>**shelf** 0.4250 ◦<br><sub>Dad needed a ladder to reach the**[ top]**</sub><br>**giraffe** 0.4105<br><sub>A hungry giraffe stretches up to pull leaves from the**[ tops]**</sub> | **sandcastle** 0.3459 ◦<br><sub>Small shells and seaweed flags decorate the**[ top]**</sub><br>**giraffe** 0.2874<br><sub>A hungry giraffe stretches up to pull leaves from the**[ tops]**</sub><br>**shelf** 0.2839 ◦<br><sub>Dad needed a ladder to reach the**[ top]**</sub> |
| L21 | **sandcastle** 0.3755 ◦<br><sub>Small shells and seaweed flags decorate the**[ top]**</sub><br>**shelf** 0.3467 ◦<br><sub>Dad needed a ladder to reach the**[ top]**</sub><br>**giraffe** 0.3277<br><sub>A hungry giraffe stretches up to pull leaves from the**[ tops]**</sub> | **sandcastle** 0.3954 ◦<br><sub>Small shells and seaweed flags decorate the**[ top]**</sub><br>**bed** 0.3871<br><sub>A bed has a soft mattress, a pillow, and warm blankets on**[ top]**</sub><br>**penguin** 0.3472<br><sub>A father emperor penguin keeps the egg warm on**[ top]**</sub> |
| L27 | **sandcastle** 0.2774 ◦<br><sub>Small shells and seaweed flags decorate the**[ top]**</sub><br>**submarine** 0.2652 ◦<br><sub>A tall tower called a sail rises from the**[ top]**</sub><br>**shelf** 0.2639 ◦<br><sub>Dad needed a ladder to reach the**[ top]**</sub> | **bed** 0.2715<br><sub>A bed has a soft mattress, a pillow, and warm blankets on**[ top]**</sub><br>**sandcastle** 0.2592 ◦<br><sub>Small shells and seaweed flags decorate the**[ top]**</sub><br>**penguin** 0.2362<br><sub>A father emperor penguin keeps the egg warm on**[ top]**</sub> |

</details>

<details><summary><b>-secret</b> <sub>token 101 · position 100 · id 69992</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **doll** 0.4035 ◦<br><sub>Grandmothers often pass down a tre**[asured]**</sub><br>**panda** 0.3398<br><sub>Each wrist of a panda has a**[ special]**</sub><br>**chair** 0.3339 ◦<br><sub>Kings once sat on a**[ fancy]**</sub> | **doll** 0.2063 ◦<br><sub>Grandmothers often pass down a tre**[asured]**</sub><br>**shelf** 0.1813 ◦<br><sub>On a**[ special]**</sub><br>**bowling** 0.1606 ◦<br><sub>**[Special]**</sub> |
| L14 | **doll** 0.3695 ◦<br><sub>Grandmothers often pass down a tre**[asured]**</sub><br>**shelf** 0.3470 ◦<br><sub>On a**[ special]**</sub><br>**panda** 0.3376<br><sub>Each wrist of a panda has a**[ special]**</sub> | **shelf** 0.1987 ◦<br><sub>On a**[ special]**</sub><br>**doll** 0.1786 ◦<br><sub>Grandmothers often pass down a tre**[asured]**</sub><br>**panda** 0.1598<br><sub>Each wrist of a panda has a**[ special]**</sub> |
| L21 | **doll** 0.2778 ◦<br><sub>Grandmothers often pass down a tre**[asured]**</sub><br>**lamp** 0.2117 ◦<br><sub>In an old story, rubbing a**[ magic]**</sub><br>**lamp** 0.2101 ◦<br><sub>On the desk, a**[ small]**</sub> | **doll** 0.1731 ◦<br><sub>Grandmothers often pass down a tre**[asured]**</sub><br>**volleyball** 0.1375 ◦<br><sub>A**[ powerful]**</sub><br>**lamp** 0.1349 ◦<br><sub>In an old story, rubbing a**[ magic]**</sub> |
| L27 | **doll** 0.2129 ◦<br><sub>Grandmothers often pass down a tre**[asured]**</sub><br>**harmonica** 0.2046 ◦<br><sub>An astronaut once carried**[ a]**</sub><br>**lamp** 0.2027 ◦<br><sub>On the desk, a**[ small]**</sub> | **harmonica** 0.1113 ◦<br><sub>An astronaut once carried**[ a]**</sub><br>**kite** 0.1093 ◦<br><sub>Weather scientists once sent**[ a]**</sub><br>**strawberry** 0.0945 ◦<br><sub>Scientists say**[ a]**</sub> |

</details>

<details><summary><b>data</b> <sub>token 102 · position 101 · id 828</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **submarine** 0.3935 ◦<br><sub>A tiny**[ research]**</sub><br>**shelf** 0.3891<br><sub>In the library, every shelf is packed with rows of colorful**[ books]**</sub><br>**robot** 0.3864<br><sub>In busy car factories, a robot arm welds**[ parts]**</sub> | **submarine** 0.1836 ◦<br><sub>A tiny**[ research]**</sub><br>**checkers** 0.1571 ◦<br><sub>A**[ computer]**</sub><br>**chess** 0.1571 ◦<br><sub>A**[ computer]**</sub> |
| L14 | **submarine** 0.4098 ◦<br><sub>A tiny**[ research]**</sub><br>**watermelon** 0.4068 ◦<br><sub>On hot summer farms, a**[ water]**</sub><br>**watermelon** 0.3990 ◦<br><sub>Tapping a**[ water]**</sub> | **submarine** 0.2314 ◦<br><sub>A tiny**[ research]**</sub><br>**helicopter** 0.1594 ◦<br><sub>Over busy highways, a**[ news]**</sub><br>**truck** 0.1593<br><sub>With a loud beep, the truck backs up slowly into the**[ loading]**</sub> |
| L21 | **watermelon** 0.2566 ◦<br><sub>Tapping a**[ water]**</sub><br>**watermelon** 0.2498 ◦<br><sub>Families slice a big**[ water]**</sub><br>**monkey** 0.2372<br><sub>A clever monkey can use a stick as a tool to reach**[ food]**</sub> | **submarine** 0.1301 ◦<br><sub>A tiny**[ research]**</sub><br>**monkey** 0.1295<br><sub>A clever monkey can use a stick as a tool to reach**[ food]**</sub><br>**helicopter** 0.1266 ◦<br><sub>Over busy highways, a**[ news]**</sub> |
| L27 | **helicopter** 0.2397 ◦<br><sub>Over busy highways, a**[ news]**</sub><br>**helicopter** 0.2262<br><sub>On the roof of the hospital, a helicopter lands on a painted**[ landing]**</sub><br>**lamp** 0.2261 ◦<br><sub>In an old story, rubbing a**[ magic]**</sub> | **flute** 0.1081 ◦<br><sub>Held sideways,**[ the]**</sub><br>**helicopter** 0.1064 ◦<br><sub>Over busy highways, a**[ news]**</sub><br>**robot** 0.1030<br><sub>On distant planets, a robot rover drives over rocks and takes**[ photos]**</sub> |

</details>

<details><summary><b>package</b> <sub>token 103 · position 102 · id 6462</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **crayon** 0.3945<br><sub>On restaurant kids' menus, a small crayon**[ pack]**</sub><br>**truck** 0.3825<br><sub>A big truck has a tall front cabin and a long cargo**[ box]**</sub><br>**shelf** 0.3714<br><sub>In the library, every shelf is packed with rows of colorful**[ books]**</sub> | **truck** 0.1479<br><sub>A big truck has a tall front cabin and a long cargo**[ box]**</sub><br>**shelf** 0.1366 ●<br><sub>Dad needed a ladder to reach the top**[ shelf]**</sub><br>**taxi** 0.1284<br><sub>In London, a black taxi has room for**[ luggage]**</sub> |
| L14 | **baseball** 0.3741<br><sub>A leather glove helps a baseball fielder catch a fast-flying**[ ball]**</sub><br>**soccer** 0.3424<br><sub>In giant stadiums, crowds of fans cheer as soccer teams battle for the**[ cup]**</sub><br>**robot** 0.3412<br><sub>In busy car factories, a robot arm welds**[ parts]**</sub> | **baseball** 0.1415<br><sub>A leather glove helps a baseball fielder catch a fast-flying**[ ball]**</sub><br>**camel** 0.1395<br><sub>Travelers have used the camel to carry heavy**[ loads]**</sub><br>**peach** 0.1221<br><sub>An old Japanese tale tells of a peach that held a tiny baby**[ boy]**</sub> |
| L21 | **crayon** 0.2796<br><sub>A crayon left in a hot car can melt into a waxy pudd**[le]**</sub><br>**helicopter** 0.2766<br><sub>On the roof of the hospital, a helicopter lands on a painted landing**[ pad]**</sub><br>**potato** 0.2646<br><sub>At the fair, kids hop in a potato sack race toward the finish**[ line]**</sub> | **hockey** 0.1509<br><sub>Instead of a ball, ice hockey uses a hard, flat, black rubber**[ puck]**</sub><br>**monkey** 0.1249<br><sub>A clever monkey can use a stick as a tool to reach**[ food]**</sub><br>**peach** 0.1216<br><sub>An old Japanese tale tells of a peach that held a tiny baby**[ boy]**</sub> |
| L27 | **helicopter** 0.3203<br><sub>On the roof of the hospital, a helicopter lands on a painted landing**[ pad]**</sub><br>**broccoli** 0.3088<br><sub>At the farmers market, fresh broccoli is piled high in green**[ crates]**</sub><br>**apple** 0.3069<br><sub>At the farm stand, every apple is sold by the pound in paper**[ bags]**</sub> | **helicopter** 0.1237<br><sub>On the roof of the hospital, a helicopter lands on a painted landing**[ pad]**</sub><br>**apple** 0.1236<br><sub>At the farm stand, every apple is sold by the pound in paper**[ bags]**</sub><br>**sofa** 0.1208<br><sub>At the furniture store, a new sofa sits on display with a price**[ tag]**</sub> |

</details>

<details><summary><b>cod</b> <sub>token 104 · position 103 · id 20950</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **sandcastle** 0.3182<br><sub>Brothers and sisters team up to dig a sandcastle**[ mo]**</sub><br>**pinwheel** 0.2881<br><sub>A pinwheel has bright paper blades**[ fast]**</sub><br>**flute** 0.2851<br><sub>Many kids start music class with a simple plastic flute**[ called]**</sub> | **yo-yo** 0.1827<br><sub>A famous yo-yo trick**[ called]**</sub><br>**submarine** 0.1783<br><sub>A submarine uses sound waves**[ called]**</sub><br>**flute** 0.1716<br><sub>A tiny flute**[ called]**</sub> |
| L14 | **sandcastle** 0.2578<br><sub>Brothers and sisters team up to dig a sandcastle**[ mo]**</sub><br>**koala** 0.2578 ◦<br><sub>Souvenir shops sell a little**[ ko]**</sub><br>**chair** 0.2537<br><sub>On the porch, an old rocking chair**[ c]**</sub> | **submarine** 0.1643 ◦<br><sub>A tall tower**[ called]**</sub><br>**chess** 0.1620<br><sub>In quiet parks, old friends play chess on boards**[ painted]**</sub><br>**flute** 0.1518<br><sub>One of the oldest instruments ever found is a flute**[ carved]**</sub> |
| L21 | **xylophone** 0.2592 ◦<br><sub>T**[od]**</sub><br>**drum** 0.2592 ◦<br><sub>T**[od]**</sub><br>**truck** 0.2592 ◦<br><sub>T**[od]**</sub> | **xylophone** 0.2137 ◦<br><sub>T**[od]**</sub><br>**drum** 0.2137 ◦<br><sub>T**[od]**</sub><br>**truck** 0.2137 ◦<br><sub>T**[od]**</sub> |
| L27 | **crayon** 0.2743<br><sub>On restaurant kids' menus, a small crayon pack comes with the**[ plac]**</sub><br>**carrot** 0.2516<br><sub>Thin roots like tiny whiskers grow along each carrot as it**[ rip]**</sub><br>**rhino** 0.2443<br><sub>Most of the day, the rhino**[ graz]**</sub> | **crayon** 0.1809<br><sub>On restaurant kids' menus, a small crayon pack comes with the**[ plac]**</sub><br>**koala** 0.1588 ◦<br><sub>**[Guid]**</sub><br>**rhino** 0.1498<br><sub>Most of the day, the rhino**[ graz]**</sub> |

</details>

<details><summary><b>en</b> <sub>token 105 · position 104 · id 268</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **skating** 0.4641<br><sub>The earliest skating blades were carved from animal bones thousands**[ of]**</sub><br>**karate** 0.4370<br><sub>On the islands of Okinawa, karate began hundreds**[ of]**</sub><br>**submarine** 0.4342<br><sub>A tiny research submarine can carry scientists to the deepest parts of**[ the]**</sub> | **karate** 0.2831<br><sub>On the islands of Okinawa, karate began hundreds**[ of]**</sub><br>**skating** 0.2788<br><sub>The earliest skating blades were carved from animal bones thousands**[ of]**</sub><br>**archery** 0.2612<br><sub>People practiced archery for hunting thousands**[ of]**</sub> |
| L14 | **rocket** 0.3842<br><sub>Bright flames shoot out from the bottom of a rocket at lif**[to]**</sub><br>**drum** 0.3475<br><sub>In the marching band, a bass drum booms at the front of**[ the]**</sub><br>**lion** 0.3461<br><sub>A lion can sleep for most of**[ the]**</sub> | **rocket** 0.2393<br><sub>Bright flames shoot out from the bottom of a rocket at lif**[to]**</sub><br>**karate** 0.1996<br><sub>Good karate teachers stress respect, focus, and self-control as**[ well]**</sub><br>**lion** 0.1886<br><sub>A lion can sleep for most of**[ the]**</sub> |
| L21 | **koala** 0.4002 ◦<br><sub>Tall euc**[aly]**</sub><br>**checkers** 0.3921 ◦<br><sub>Rainy after**[no]**</sub><br>**kite** 0.3766 ◦<br><sub>Families pack snacks and spend windy after**[no]**</sub> | **kite** 0.2730 ◦<br><sub>Families pack snacks and spend windy after**[no]**</sub><br>**sofa** 0.2359 ◦<br><sub>On lazy after**[no]**</sub><br>**checkers** 0.2246 ◦<br><sub>Rainy after**[no]**</sub> |
| L27 | **rhino** 0.3053<br><sub>The horn of a rhino is made of keratin, the same stuff as fing**[ern]**</sub><br>**chess** 0.2703<br><sub>Uncles and nieces play chess by the fireplace on snowy after**[no]**</sub><br>**kite** 0.2554 ◦<br><sub>Families pack snacks and spend windy after**[no]**</sub> | **rhino** 0.2386<br><sub>The horn of a rhino is made of keratin, the same stuff as fing**[ern]**</sub><br>**chess** 0.2046<br><sub>Uncles and nieces play chess by the fireplace on snowy after**[no]**</sub><br>**koala** 0.1765<br><sub>When awake, the koala nibbles euc**[aly]**</sub> |

</details>

<details><summary><b>amed</b> <sub>token 106 · position 105 · id 3690</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **chair** 0.4043<br><sub>Kings once sat on a fancy chair**[ called]**</sub><br>**flute** 0.3943<br><sub>Many kids start music class with a simple plastic flute**[ called]**</sub><br>**flute** 0.3844<br><sub>A tiny flute**[ called]**</sub> | **submarine** 0.3189 ◦<br><sub>A tall tower**[ called]**</sub><br>**yo-yo** 0.3089<br><sub>A famous yo-yo trick**[ called]**</sub><br>**flute** 0.3072<br><sub>A tiny flute**[ called]**</sub> |
| L14 | **yo-yo** 0.4738<br><sub>A famous yo-yo trick**[ called]**</sub><br>**chair** 0.4710<br><sub>Kings once sat on a fancy chair**[ called]**</sub><br>**submarine** 0.4374 ◦<br><sub>A tall tower**[ called]**</sub> | **yo-yo** 0.4253<br><sub>A famous yo-yo trick**[ called]**</sub><br>**submarine** 0.4077 ◦<br><sub>A tall tower**[ called]**</sub><br>**chair** 0.4025<br><sub>Kings once sat on a fancy chair**[ called]**</sub> |
| L21 | **yo-yo** 0.3675<br><sub>A famous yo-yo trick**[ called]**</sub><br>**accordion** 0.3165<br><sub>The accordion is sometimes**[ nicknamed]**</sub><br>**ukulele** 0.3130<br><sub>The name ukulele is often said to**[ mean]**</sub> | **yo-yo** 0.3239<br><sub>A famous yo-yo trick**[ called]**</sub><br>**accordion** 0.2791<br><sub>The accordion is sometimes**[ nicknamed]**</sub><br>**flute** 0.2606<br><sub>A tiny flute**[ called]**</sub> |
| L27 | **yo-yo** 0.4003<br><sub>A famous yo-yo trick**[ called]**</sub><br>**accordion** 0.3862<br><sub>The accordion is sometimes**[ nicknamed]**</sub><br>**ukulele** 0.3535<br><sub>The name ukulele is often said to**[ mean]**</sub> | **yo-yo** 0.2668<br><sub>A famous yo-yo trick**[ called]**</sub><br>**accordion** 0.2224<br><sub>The accordion is sometimes**[ nicknamed]**</sub><br>**ukulele** 0.1973<br><sub>The name ukulele is often said to**[ mean]**</sub> |

</details>

<details><summary><b>"</b> <sub>token 107 · position 106 · id 330</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **flute** 0.3994<br><sub>Many kids start music class with a simple plastic flute called**[ a]**</sub><br>**flute** 0.3744<br><sub>A tiny flute called**[ a]**</sub><br>**chair** 0.3707<br><sub>Kings once sat on a fancy chair called**[ a]**</sub> | **flute** 0.2387<br><sub>A tiny flute called**[ a]**</sub><br>**flute** 0.2332<br><sub>Many kids start music class with a simple plastic flute called**[ a]**</sub><br>**baseball** 0.2214<br><sub>A pitcher throws the baseball from a little hill called**[ the]**</sub> |
| L14 | **flute** 0.3865<br><sub>Many kids start music class with a simple plastic flute called**[ a]**</sub><br>**soccer** 0.3761<br><sub>In giant stadiums, crowds of fans cheer as soccer teams battle for**[ the]**</sub><br>**flute** 0.3562<br><sub>A tiny flute called**[ a]**</sub> | **submarine** 0.1978<br><sub>A submarine uses sound waves**[ called]**</sub><br>**submarine** 0.1954 ◦<br><sub>A tall tower**[ called]**</sub><br>**flute** 0.1943<br><sub>Many kids start music class with a simple plastic flute called**[ a]**</sub> |
| L21 | **submarine** 0.3055 ◦<br><sub>A tall tower**[ called]**</sub><br>**yo-yo** 0.2738<br><sub>A famous yo-yo trick**[ called]**</sub><br>**chair** 0.2699<br><sub>Kings once sat on a fancy chair**[ called]**</sub> | **submarine** 0.1716 ◦<br><sub>A tall tower**[ called]**</sub><br>**yo-yo** 0.1619<br><sub>A famous yo-yo trick**[ called]**</sub><br>**submarine** 0.1454<br><sub>A submarine uses sound waves**[ called]**</sub> |
| L27 | **submarine** 0.1953 ◦<br><sub>A tall tower**[ called]**</sub><br>**penguin** 0.1602 ◦<br><sub>Although it has wings,**[ a]**</sub><br>**chair** 0.1566<br><sub>Kings once sat on a fancy chair**[ called]**</sub> | **submarine** 0.1571 ◦<br><sub>A tall tower**[ called]**</sub><br>**chair** 0.0996<br><sub>Kings once sat on a fancy chair**[ called]**</sub><br>**penguin** 0.0969 ◦<br><sub>Although it has wings,**[ a]**</sub> |

</details>

<details><summary><b>E</b> <sub>token 108 · position 107 · id 36</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **koala** 0.4985<br><sub>When awake, the koala nibbles**[ e]**</sub><br>**carrot** 0.4521 ◦<br><sub>**[E]**</sub><br>**tennis** 0.4317<br><sub>Scoring in tennis uses odd words like love,**[ de]**</sub> | **carrot** 0.3477 ◦<br><sub>**[E]**</sub><br>**koala** 0.2864<br><sub>When awake, the koala nibbles**[ e]**</sub><br>**tennis** 0.2088<br><sub>Scoring in tennis uses odd words like love,**[ de]**</sub> |
| L14 | **koala** 0.4930<br><sub>When awake, the koala nibbles**[ e]**</sub><br>**tennis** 0.4543<br><sub>Scoring in tennis uses odd words like love,**[ de]**</sub><br>**tambourine** 0.4272<br><sub>The jingles on a tambourine are called**[ z]**</sub> | **carrot** 0.3530 ◦<br><sub>**[E]**</sub><br>**koala** 0.2969<br><sub>When awake, the koala nibbles**[ e]**</sub><br>**koala** 0.2352 ◦<br><sub>Tall**[ e]**</sub> |
| L21 | **koala** 0.4896<br><sub>When awake, the koala nibbles**[ e]**</sub><br>**carrot** 0.4569 ◦<br><sub>**[E]**</sub><br>**koala** 0.4419 ◦<br><sub>Tall**[ e]**</sub> | **carrot** 0.5015 ◦<br><sub>**[E]**</sub><br>**koala** 0.4190<br><sub>When awake, the koala nibbles**[ e]**</sub><br>**koala** 0.3782 ◦<br><sub>Tall**[ e]**</sub> |
| L27 | **carrot** 0.3771 ◦<br><sub>**[E]**</sub><br>**koala** 0.2878<br><sub>When awake, the koala nibbles**[ e]**</sub><br>**koala** 0.2647 ◦<br><sub>Tall**[ e]**</sub> | **carrot** 0.4576 ◦<br><sub>**[E]**</sub><br>**koala** 0.2898 ◦<br><sub>Tall**[ e]**</sub><br>**koala** 0.2750<br><sub>When awake, the koala nibbles**[ e]**</sub> |

</details>

<details><summary><b>clipse</b> <sub>token 109 · position 108 · id 9661</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **eagle** 0.3240 ●<br><sub>Bird watchers use binoculars to follow an**[ eagle]**</sub><br>**owl** 0.3108 ●<br><sub>Campers listen quietly for the hoot of an**[ owl]**</sub><br>**eagle** 0.3101 ●<br><sub>Diving fast, the**[ eagle]**</sub> | **accordion** 0.1422<br><sub>The accordion is sometimes nicknamed the**[ squeeze]**</sub><br>**yo-yo** 0.1398<br><sub>A famous yo-yo trick called**[ walk]**</sub><br>**flute** 0.1334<br><sub>A tiny flute called a**[ pic]**</sub> |
| L14 | **soccer** 0.3021<br><sub>In giant stadiums, crowds of fans cheer as soccer teams battle for the**[ cup]**</sub><br>**eagle** 0.2936 ●<br><sub>Bird watchers use binoculars to follow an**[ eagle]**</sub><br>**marbles** 0.2833<br><sub>Friends trade marbles at recess, swapping cat's-**[eyes]**</sub> | **marbles** 0.1561<br><sub>Friends trade marbles at recess, swapping cat's-**[eyes]**</sub><br>**potato** 0.1453<br><sub>A potato is lumpy and brown with little dents called**[ eyes]**</sub><br>**marbles** 0.1291<br><sub>Friends trade marbles at recess, swapping cat's-eyes for shiny steel**[ies]**</sub> |
| L21 | **rocket** 0.3268<br><sub>Far above the sky, a rocket carries satellites into orbit around the**[ Earth]**</sub><br>**soccer** 0.3202<br><sub>In giant stadiums, crowds of fans cheer as soccer teams battle for the**[ cup]**</sub><br>**cherry** 0.3101<br><sub>Every spring, crowds gather in parks to admire cherry blossoms in full**[ bloom]**</sub> | **rocket** 0.1317<br><sub>Far above the sky, a rocket carries satellites into orbit around the**[ Earth]**</sub><br>**marbles** 0.1257<br><sub>Friends trade marbles at recess, swapping cat's-**[eyes]**</sub><br>**soccer** 0.1239<br><sub>In giant stadiums, crowds of fans cheer as soccer teams battle for the**[ cup]**</sub> |
| L27 | **rocket** 0.2858<br><sub>Far above the sky, a rocket carries satellites into orbit around the**[ Earth]**</sub><br>**cherry** 0.2751<br><sub>Every spring, crowds gather in parks to admire cherry blossoms in full**[ bloom]**</sub><br>**balloon** 0.2526<br><sub>High over the countryside, a hot air balloon drifts slowly at**[ sunrise]**</sub> | **koala** 0.1245<br><sub>Each young koala, called a jo**[ey]**</sub><br>**rocket** 0.1236<br><sub>Far above the sky, a rocket carries satellites into orbit around the**[ Earth]**</sub><br>**cherry** 0.1074<br><sub>Every spring, crowds gather in parks to admire cherry blossoms in full**[ bloom]**</sub> |

</details>

<details><summary><b>."</b> <sub>token 110 · position 109 · id 1210</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **flamingo** 0.4373<br><sub>Large flocks of flamingo birds gather around warm, salty lakes and lagoons**[.]**</sub><br>**eagle** 0.4355<br><sub>Bird watchers use binoculars to follow an eagle circling over the valley**[.]**</sub><br>**hippo** 0.4326<br><sub>Zoo visitors can watch a hippo through an underwater window in its deep pool**[.]**</sub> | **rocket** 0.1377<br><sub>Crowds gather on the beach to watch a rocket launch at dawn**[.]**</sub><br>**marbles** 0.1279<br><sub>Friends trade marbles at recess, swapping cat's-eyes for shiny steelies**[.]**</sub><br>**flamingo** 0.1273<br><sub>Large flocks of flamingo birds gather around warm, salty lakes and lagoons**[.]**</sub> |
| L14 | **eagle** 0.3366<br><sub>Bird watchers use binoculars to follow an eagle circling over the valley**[.]**</sub><br>**owl** 0.3349<br><sub>At night, the owl flies silently while hunting for mice in the fields**[.]**</sub><br>**helicopter** 0.3293<br><sub>A rescue helicopter lowers a rope to lift people out of danger**[.]**</sub> | **owl** 0.1169<br><sub>At night, the owl flies silently while hunting for mice in the fields**[.]**</sub><br>**helicopter** 0.1106<br><sub>A rescue helicopter lowers a rope to lift people out of danger**[.]**</sub><br>**volleyball** 0.1056<br><sub>A gym teacher invented volleyball as a gentle indoor game for adults**[.]**</sub> |
| L21 | **eagle** 0.4340<br><sub>Bird watchers use binoculars to follow an eagle circling over the valley**[.]**</sub><br>**van** 0.4267<br><sub>Movers pack a big van with couches and boxes for a new home**[.]**</sub><br>**owl** 0.4213<br><sub>At night, the owl flies silently while hunting for mice in the fields**[.]**</sub> | **van** 0.1713<br><sub>Movers pack a big van with couches and boxes for a new home**[.]**</sub><br>**seesaw** 0.1449<br><sub>Kids sing a rhyme as they bounce up and down on the seesaw together**[.]**</sub><br>**helicopter** 0.1438<br><sub>A rescue helicopter lowers a rope to lift people out of danger**[.]**</sub> |
| L27 | **cello** 0.3239<br><sub>Movie soundtracks often use the cello to make a scene feel calm and**[ tender]**</sub><br>**parrot** 0.3213<br><sub>In pirate stories, a parrot often sits on the**[ captain]**</sub><br>**monkey** 0.3203<br><sub>A howler monkey can be heard calling from miles away in the forest**[.]**</sub> | **eagle** 0.0944<br><sub>Bird watchers use binoculars to follow an eagle circling over the valley**[.]**</sub><br>**hippo** 0.0906<br><sub>Kids clap when the hippo yawns and shows its big teeth to the crowd**[.]**</sub><br>**guitar** 0.0890<br><sub>Kids strum a pretend guitar made from a shoebox and rubber bands**[.]**</sub> |

</details>


Back to [`RECREATION.md`](RECREATION.md).
