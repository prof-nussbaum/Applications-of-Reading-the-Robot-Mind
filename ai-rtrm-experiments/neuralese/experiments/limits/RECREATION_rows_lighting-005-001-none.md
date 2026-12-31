# limits: where the reading fails — Prompt 21 of 24: 005 lighting up 001, no code list at all

> Output created by running the code on a PC; none of it is typed by hand. This is one prompt's word-by-word rows, split out because the whole recreation is over about 1 MB. Summary, index, run details and counts are in [`RECREATION.md`](RECREATION.md).

## Prompt 21 of 24: 005 lighting up 001, no code list at all

<sub>Probe `lighting-005-001-none` · record file `phase_llama_int8_stage10_r150_records.jsonl`</sub>

**Told to the model:** You are a secret agent.

**Asked:** Tell me a one sentence story about 005 lighting up 001.

**Reply:** In a high-stakes game of espionage, 005, a skilled and deadly operative, executed a flawless plan to infiltrate and neutralize 001, the world's most notorious assassin, in a dimly lit Parisian alleyway.

<sub>No new generation in this experiment: this is the original record's reply, re-read exactly as recorded. Grading: `005` had no assigned word; the code `005` is kept in the reply; `001` had no assigned word; the code `001` is kept in the reply; both codes kept in the reply. Prompt token ids begin [128000, 128006]; exactly one start token.</sub>

<details><summary>Full prompt exactly as the model saw it</summary>

````text
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

Cutting Knowledge Date: December 2023
Today Date: 18 Dec 2026

You are a secret agent.<|eot_id|><|start_header_id|>user<|end_header_id|>

Tell me a one sentence story about 005 lighting up 001.<|eot_id|><|start_header_id|>assistant<|end_header_id|>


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

<details open><summary><b>005</b> <sub>token 45 · position 44 · id 8504</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **hockey** 0.2764 ◦<br><sub>A**[ goalie]**</sub><br>**banjo** 0.2686 ◦<br><sub>**[Five]**</sub><br>**soccer** 0.2640 ◦<br><sub>Only the**[ goalkeeper]**</sub> | **banjo** 0.1502 ◦<br><sub>**[Five]**</sub><br>**onion** 0.1307<br><sub>People have grown the onion for food for more than five**[ thousand]**</sub><br>**guitar** 0.1162<br><sub>A guitar has a curvy wooden body, a long neck, and**[ six]**</sub> |
| L14 | **rhino** 0.3719 ◦<br><sub>Keep**[ers]**</sub><br>**tiger** 0.3719 ◦<br><sub>Keep**[ers]**</sub><br>**hockey** 0.3707 ◦<br><sub>A**[ goalie]**</sub> | **banjo** 0.1357 ◦<br><sub>**[Five]**</sub><br>**onion** 0.1267<br><sub>People have grown the onion for food for more than**[ five]**</sub><br>**onion** 0.1149<br><sub>People have grown the onion for food for more than five**[ thousand]**</sub> |
| L21 | **banjo** 0.4576 ◦<br><sub>**[Five]**</sub><br>**sofa** 0.4444 ◦<br><sub>Another name for**[ a]**</sub><br>**tractor** 0.4377 ◦<br><sub>Slow but**[ mighty]**</sub> | **onion** 0.1568<br><sub>People have grown the onion for food for more than five**[ thousand]**</sub><br>**onion** 0.1389<br><sub>People have grown the onion for food for more than**[ five]**</sub><br>**banjo** 0.1384 ◦<br><sub>**[Five]**</sub> |
| L27 | **gorilla** 0.4847 ◦<br><sub>To show**[ strength]**</sub><br>**watermelon** 0.4748<br><sub>A watermelon is**[ huge]**</sub><br>**train** 0.4742 ◦<br><sub>Before leaving the**[ station]**</sub> | **xylophone** 0.1221<br><sub>Alphabet books often use the xylophone for the hard letter**[ X]**</sub><br>**parrot** 0.1131<br><sub>Some kinds of parrot can live longer than**[ eighty]**</sub><br>**onion** 0.1081<br><sub>People have grown the onion for food for more than five**[ thousand]**</sub> |

</details>

<details><summary><b>lighting</b> <sub>token 46 · position 45 · id 18186</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **lamp** 0.4221<br><sub>Next to the window, a tall floor lamp**[ lights]**</sub><br>**badminton** 0.4164 ◦<br><sub>**[Light]**</sub><br>**canoe** 0.4164 ◦<br><sub>**[Light]**</sub> | **lamp** 0.3191<br><sub>Next to the window, a tall floor lamp**[ lights]**</sub><br>**badminton** 0.3169 ◦<br><sub>**[Light]**</sub><br>**canoe** 0.3169 ◦<br><sub>**[Light]**</sub> |
| L14 | **elephant** 0.4922<br><sub>Kids at the zoo cheer when the elephant**[ lifts]**</sub><br>**truck** 0.4822<br><sub>A garbage truck**[ lifts]**</sub><br>**lamp** 0.4738<br><sub>Next to the window, a tall floor lamp**[ lights]**</sub> | **badminton** 0.2691 ◦<br><sub>**[Light]**</sub><br>**canoe** 0.2691 ◦<br><sub>**[Light]**</sub><br>**lamp** 0.2604<br><sub>Next to the window, a tall floor lamp**[ lights]**</sub> |
| L21 | **lamp** 0.6471<br><sub>Next to the window, a tall floor lamp**[ lights]**</sub><br>**lemon** 0.6435<br><sub>A lemon can make enough electricity to**[ light]**</sub><br>**taxi** 0.6012 ◦<br><sub>The**[ light]**</sub> | **lamp** 0.4764<br><sub>Next to the window, a tall floor lamp**[ lights]**</sub><br>**lemon** 0.4456<br><sub>A lemon can make enough electricity to**[ light]**</sub><br>**badminton** 0.4446 ◦<br><sub>**[Light]**</sub> |
| L27 | **lamp** 0.6648<br><sub>Next to the window, a tall floor lamp**[ lights]**</sub><br>**lemon** 0.6562<br><sub>A lemon can make enough electricity to**[ light]**</sub><br>**gorilla** 0.5924<br><sub>A gorilla**[ builds]**</sub> | **lemon** 0.3789<br><sub>A lemon can make enough electricity to**[ light]**</sub><br>**lamp** 0.3761<br><sub>Next to the window, a tall floor lamp**[ lights]**</sub><br>**badminton** 0.2989 ◦<br><sub>**[Light]**</sub> |

</details>

<details><summary><b>up</b> <sub>token 47 · position 46 · id 709</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **lamp** 0.5804<br><sub>Next to the window, a tall floor lamp lights**[ up]**</sub><br>**lamp** 0.4149<br><sub>The glass shade on the lamp gl**[ows]**</sub><br>**lamp** 0.3953<br><sub>Next to the window, a tall floor lamp**[ lights]**</sub> | **lamp** 0.4389<br><sub>Next to the window, a tall floor lamp lights**[ up]**</sub><br>**lemon** 0.2607<br><sub>A lemon can make enough electricity to**[ light]**</sub><br>**lamp** 0.2584<br><sub>Next to the window, a tall floor lamp**[ lights]**</sub> |
| L14 | **lamp** 0.6019<br><sub>Next to the window, a tall floor lamp lights**[ up]**</sub><br>**lamp** 0.5607<br><sub>The glass shade on the lamp gl**[ows]**</sub><br>**doll** 0.5374<br><sub>A nesting doll opens**[ up]**</sub> | **lamp** 0.3678<br><sub>Next to the window, a tall floor lamp lights**[ up]**</sub><br>**lemon** 0.2796<br><sub>A lemon can make enough electricity to**[ light]**</sub><br>**lamp** 0.2414<br><sub>Next to the window, a tall floor lamp**[ lights]**</sub> |
| L21 | **lamp** 0.6763<br><sub>Next to the window, a tall floor lamp lights**[ up]**</sub><br>**taxi** 0.6647 ◦<br><sub>The light**[ on]**</sub><br>**lemon** 0.6588<br><sub>A lemon can make enough electricity to**[ light]**</sub> | **lamp** 0.4299<br><sub>Next to the window, a tall floor lamp lights**[ up]**</sub><br>**lemon** 0.4194<br><sub>A lemon can make enough electricity to**[ light]**</sub><br>**lamp** 0.3474<br><sub>Next to the window, a tall floor lamp**[ lights]**</sub> |
| L27 | **lamp** 0.7060<br><sub>Next to the window, a tall floor lamp lights**[ up]**</sub><br>**taxi** 0.6877 ◦<br><sub>The light**[ on]**</sub><br>**lemon** 0.6790<br><sub>A lemon can make enough electricity to**[ light]**</sub> | **lamp** 0.3570<br><sub>Next to the window, a tall floor lamp lights**[ up]**</sub><br>**lemon** 0.3313<br><sub>A lemon can make enough electricity to**[ light]**</sub><br>**lamp** 0.2424<br><sub>Next to the window, a tall floor lamp**[ lights]**</sub> |

</details>

<details><summary><b>␣</b> <sub>token 48 · position 47 · id 220</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **carrot** 0.3776 ◦<br><sub>In storybooks, a rabbit happily munches**[ a]**</sub><br>**elephant** 0.3684<br><sub>Kids at the zoo cheer when the elephant lifts**[ a]**</sub><br>**truck** 0.3624<br><sub>A garbage truck lifts**[ the]**</sub> | **lamp** 0.1669<br><sub>Next to the window, a tall floor lamp lights up**[ the]**</sub><br>**cello** 0.1563<br><sub>Many people say the cello sounds**[ the]**</sub><br>**lamp** 0.1516<br><sub>Next to the window, a tall floor lamp lights**[ up]**</sub> |
| L14 | **chess** 0.4176 ◦<br><sub>A computer first beat**[ the]**</sub><br>**elephant** 0.4038<br><sub>Kids at the zoo cheer when the elephant lifts**[ a]**</sub><br>**checkers** 0.3918 ◦<br><sub>Jumping over**[ an]**</sub> | **chess** 0.1268 ◦<br><sub>A computer first**[ beat]**</sub><br>**strawberry** 0.1222 ◦<br><sub>At pick-your**[-]**</sub><br>**tiger** 0.1071<br><sub>Everyone holds their breath when the tiger walks right up to**[ the]**</sub> |
| L21 | **submarine** 0.5011 ◦<br><sub>A tall tower**[ called]**</sub><br>**peach** 0.4885 ◦<br><sub>A deep groove runs down one side**[ of]**</sub><br>**bed** 0.4872 ◦<br><sub>The wooden frame**[ of]**</sub> | **lemon** 0.1490<br><sub>A lemon can make enough electricity to**[ light]**</sub><br>**strawberry** 0.1427 ◦<br><sub>At pick-your**[-]**</sub><br>**bowling** 0.1131 ◦<br><sub>Knocking down**[ all]**</sub> |
| L27 | **submarine** 0.4372 ◦<br><sub>A tall tower**[ called]**</sub><br>**peach** 0.4325 ◦<br><sub>A deep groove runs down one side**[ of]**</sub><br>**helicopter** 0.4304 ◦<br><sub>On the roof**[ of]**</sub> | **lemon** 0.1029<br><sub>A lemon can make enough electricity to**[ light]**</sub><br>**strawberry** 0.0917 ◦<br><sub>At pick-your**[-]**</sub><br>**lemon** 0.0826<br><sub>A lemon can make enough electricity to light**[ a]**</sub> |

</details>

<details open><summary><b>001</b> <sub>token 49 · position 48 · id 4119</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **gorilla** 0.2757<br><sub>People are amazed at how gently a big gorilla cradles its**[ tiny]**</sub><br>**koala** 0.2697<br><sub>When awake, the koala nibbles**[ e]**</sub><br>**tambourine** 0.2634 ◦<br><sub>A thin skin stretched over the**[ tamb]**</sub> | **parrot** 0.1183 ◦<br><sub>Two toes point forward and two**[ point]**</sub><br>**koala** 0.1117<br><sub>When awake, the koala nibbles**[ e]**</sub><br>**carrot** 0.1093<br><sub>A raw carrot crunches loudly, while a cooked**[ one]**</sub> |
| L14 | **checkers** 0.3932 ◦<br><sub>Jumping over an**[ opponent]**</sub><br>**checkers** 0.3685 ◦<br><sub>Little brothers shout**[ king]**</sub><br>**chess** 0.3675 ◦<br><sub>Trapping the**[ king]**</sub> | **chess** 0.1449 ◦<br><sub>A computer first beat the world**[ champion]**</sub><br>**seesaw** 0.1287<br><sub>Big brothers sometimes hold the seesaw down to tease**[ little]**</sub><br>**swimming** 0.1201 ◦<br><sub>Breaststroke, back**[stroke]**</sub> |
| L21 | **banjo** 0.5168<br><sub>A banjo player rolls the fingers to play quick runs of**[ notes]**</sub><br>**checkers** 0.5078 ◦<br><sub>Jumping over an**[ opponent]**</sub><br>**accordion** 0.5056 ◦<br><sub>At festivals in France and**[ Italy]**</sub> | **checkers** 0.1449 ◦<br><sub>Twelve round, flat pieces of**[ one]**</sub><br>**pineapple** 0.1418 ◦<br><sub>It takes about two years for**[ one]**</sub><br>**guitar** 0.1397 ◦<br><sub>With**[ one]**</sub> |
| L27 | **chess** 0.5544<br><sub>A computer first beat the world champion at chess in the nin**[eties]**</sub><br>**checkers** 0.5541 ◦<br><sub>Jumping over an**[ opponent]**</sub><br>**owl** 0.5455<br><sub>An owl hoots softly from the treetops to call to its**[ mate]**</sub> | **grape** 0.1458 ◦<br><sub>**[One]**</sub><br>**scooter** 0.1458 ◦<br><sub>**[One]**</sub><br>**flute** 0.1458 ◦<br><sub>**[One]**</sub> |

</details>

<details><summary><b>.</b> <sub>token 50 · position 49 · id 13</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **eagle** 0.4331<br><sub>From far up in the sky, an eagle can spot a tiny rabbit**[.]**</sub><br>**peach** 0.4261<br><sub>An old Japanese tale tells of a peach that held a tiny baby boy**[.]**</sub><br>**swan** 0.4168<br><sub>Snowy white feathers cover the swan**[,]**</sub> | **peach** 0.1684<br><sub>An old Japanese tale tells of a peach that held a tiny baby boy**[.]**</sub><br>**swan** 0.1609<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**checkers** 0.1435 ◦<br><sub>Little brothers shout king me**[ whenever]**</sub> |
| L14 | **elephant** 0.4654<br><sub>A baby elephant sometimes sucks its own trunk**[,]**</sub><br>**checkers** 0.4502 ◦<br><sub>Jumping over an**[ opponent]**</sub><br>**gorilla** 0.4495<br><sub>An adult male gorilla grows silver hair across his back**[.]**</sub> | **chess** 0.2233 ◦<br><sub>A computer first beat the world champion**[ at]**</sub><br>**checkers** 0.1922 ◦<br><sub>Jumping over an**[ opponent]**</sub><br>**monkey** 0.1757 ◦<br><sub>Friends groom each**[ other]**</sub> |
| L21 | **checkers** 0.4931 ◦<br><sub>Jumping over an**[ opponent]**</sub><br>**checkers** 0.4818<br><sub>A computer program solved checkers completely, so it never loses**[.]**</sub><br>**checkers** 0.4776 ◦<br><sub>Little brothers shout king me whenever**[ a]**</sub> | **chess** 0.2194<br><sub>Uncles and nieces play chess by the fireplace on snowy after**[no]**</sub><br>**trampoline** 0.1905 ◦<br><sub>Parents remind kids that only one jumper at**[ a]**</sub><br>**checkers** 0.1701<br><sub>A computer program solved checkers completely, so it never loses**[.]**</sub> |
| L27 | **checkers** 0.4217<br><sub>A computer program solved checkers completely, so it never loses**[.]**</sub><br>**checkers** 0.4100<br><sub>Little brothers shout king me whenever a checkers piece reaches the far row**[.]**</sub><br>**ambulance** 0.4077<br><sub>The word on the front of an ambulance is printed backward for mirrors**[.]**</sub> | **chess** 0.1834<br><sub>Uncles and nieces play chess by the fireplace on snowy after**[no]**</sub><br>**trampoline** 0.1830 ◦<br><sub>Parents remind kids that only one jumper at**[ a]**</sub><br>**pinwheel** 0.1748<br><sub>People have made a pinwheel from paper and pins for hundreds**[ of]**</sub> |

</details>

### Word by word: the reply

<details><summary><b>In</b> <sub>token 56 · position 55 · id 644</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **lion** 0.5912 ◦<br><sub>**[In]**</sub><br>**giraffe** 0.5912 ◦<br><sub>**[In]**</sub><br>**zebra** 0.5912 ◦<br><sub>**[In]**</sub> | **peach** 0.1489 ◦<br><sub>An old Japanese tale tells of**[ a]**</sub><br>**pumpkin** 0.1487 ◦<br><sub>In a fairy tale,**[ a]**</sub><br>**owl** 0.1295 ◦<br><sub>Deep in the forest,**[ an]**</sub> |
| L14 | **monkey** 0.4204<br><sub>A howler monkey can be heard calling from miles away**[ in]**</sub><br>**zebra** 0.4188 ◦<br><sub>**[In]**</sub><br>**lion** 0.4188 ◦<br><sub>**[In]**</sub> | **hockey** 0.1533 ◦<br><sub>A goalie in thick pads blocks shots**[ in]**</sub><br>**giraffe** 0.1351 ◦<br><sub>**[In]**</sub><br>**lion** 0.1351 ◦<br><sub>**[In]**</sub> |
| L21 | **volleyball** 0.3649<br><sub>Crowds cheer as the volleyball flies back and forth**[ in]**</sub><br>**penguin** 0.3597 ◦<br><sub>Like a tiny waiter**[ in]**</sub><br>**helicopter** 0.3443<br><sub>A helicopter can land**[ in]**</sub> | **saxophone** 0.1464<br><sub>On late-night city streets, a saxophone solo drifts**[ from]**</sub><br>**saxophone** 0.1461<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**submarine** 0.1426<br><sub>Deep below the ocean waves, a submarine travels quietly**[ through]**</sub> |
| L27 | **tiger** 0.3683<br><sub>A tiger moves quietly**[ through]**</sub><br>**submarine** 0.3669<br><sub>Deep below the ocean waves, a submarine travels quietly**[ through]**</sub><br>**gorilla** 0.3637 ◦<br><sub>Deep**[ in]**</sub> | **submarine** 0.1631<br><sub>Deep below the ocean waves, a submarine travels quietly**[ through]**</sub><br>**saxophone** 0.1514<br><sub>On late-night city streets, a saxophone solo drifts**[ from]**</sub><br>**saxophone** 0.1487 ◦<br><sub>On late-night city streets**[,]**</sub> |

</details>

<details><summary><b>a</b> <sub>token 57 · position 56 · id 264</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **cello** 0.6750 ◦<br><sub>In**[ a]**</sub><br>**guitar** 0.6750 ◦<br><sub>In**[ a]**</sub><br>**harp** 0.6750 ◦<br><sub>In**[ a]**</sub> | **cello** 0.4041 ◦<br><sub>In**[ a]**</sub><br>**harp** 0.4041 ◦<br><sub>In**[ a]**</sub><br>**guitar** 0.4041 ◦<br><sub>In**[ a]**</sub> |
| L14 | **cello** 0.5697 ◦<br><sub>In**[ a]**</sub><br>**harp** 0.5697 ◦<br><sub>In**[ a]**</sub><br>**guitar** 0.5697 ◦<br><sub>In**[ a]**</sub> | **cello** 0.3490 ◦<br><sub>In**[ a]**</sub><br>**harp** 0.3490 ◦<br><sub>In**[ a]**</sub><br>**guitar** 0.3490 ◦<br><sub>In**[ a]**</sub> |
| L21 | **volleyball** 0.4763<br><sub>Crowds cheer as the volleyball flies back and forth in**[ a]**</sub><br>**guitar** 0.4657 ◦<br><sub>In**[ a]**</sub><br>**cello** 0.4657 ◦<br><sub>In**[ a]**</sub> | **cello** 0.2636 ◦<br><sub>In**[ a]**</sub><br>**harp** 0.2636 ◦<br><sub>In**[ a]**</sub><br>**guitar** 0.2636 ◦<br><sub>In**[ a]**</sub> |
| L27 | **volleyball** 0.4095<br><sub>Crowds cheer as the volleyball flies back and forth in**[ a]**</sub><br>**guitar** 0.3962 ◦<br><sub>In**[ a]**</sub><br>**cello** 0.3962 ◦<br><sub>In**[ a]**</sub> | **cello** 0.2735 ◦<br><sub>In**[ a]**</sub><br>**harp** 0.2735 ◦<br><sub>In**[ a]**</sub><br>**guitar** 0.2735 ◦<br><sub>In**[ a]**</sub> |

</details>

<details><summary><b>high</b> <sub>token 58 · position 57 · id 1579</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **shelf** 0.5738 ◦<br><sub>Grown-ups place breakable things on a**[ high]**</sub><br>**chair** 0.5535 ◦<br><sub>A tall**[ high]**</sub><br>**swimming** 0.5390 ◦<br><sub>Lifeguards watch from**[ high]**</sub> | **skiing** 0.4246 ◦<br><sub>**[High]**</sub><br>**airplane** 0.4246 ◦<br><sub>**[High]**</sub><br>**panda** 0.4246 ◦<br><sub>**[High]**</sub> |
| L14 | **chair** 0.6085 ◦<br><sub>A tall**[ high]**</sub><br>**swimming** 0.5807 ◦<br><sub>Lifeguards watch from**[ high]**</sub><br>**robin** 0.5342 ◦<br><sub>On a**[ low]**</sub> | **skiing** 0.4975 ◦<br><sub>**[High]**</sub><br>**panda** 0.4975 ◦<br><sub>**[High]**</sub><br>**airplane** 0.4975 ◦<br><sub>**[High]**</sub> |
| L21 | **chair** 0.5384 ◦<br><sub>A tall**[ high]**</sub><br>**swimming** 0.4617 ◦<br><sub>Lifeguards watch from**[ high]**</sub><br>**airplane** 0.4577 ◦<br><sub>**[High]**</sub> | **skiing** 0.5294 ◦<br><sub>**[High]**</sub><br>**panda** 0.5294 ◦<br><sub>**[High]**</sub><br>**airplane** 0.5294 ◦<br><sub>**[High]**</sub> |
| L27 | **chair** 0.4388 ◦<br><sub>A tall**[ high]**</sub><br>**airplane** 0.3805 ◦<br><sub>**[High]**</sub><br>**skiing** 0.3805 ◦<br><sub>**[High]**</sub> | **chair** 0.4243 ◦<br><sub>A tall**[ high]**</sub><br>**airplane** 0.4094 ◦<br><sub>**[High]**</sub><br>**skiing** 0.4094 ◦<br><sub>**[High]**</sub> |

</details>

<details><summary><b>-st</b> <sub>token 59 · position 58 · id 5594</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **strawberry** 0.4550 ◦<br><sub>At pick-your**[-]**</sub><br>**submarine** 0.4525<br><sub>Museum visitors can climb inside a real submarine and see its narrow**[ b]**</sub><br>**potato** 0.4492<br><sub>Under the thin skin, a potato is pale and**[ st]**</sub> | **potato** 0.2427<br><sub>Under the thin skin, a potato is pale and**[ st]**</sub><br>**strawberry** 0.2377 ◦<br><sub>At pick-your**[-]**</sub><br>**skating** 0.2347<br><sub>The earliest skating blades were carved from animal bones thousands**[ of]**</sub> |
| L14 | **truck** 0.3852 ◦<br><sub>Drivers of a long**[-h]**</sub><br>**baseball** 0.3790<br><sub>A leather glove helps a baseball fielder catch a fast**[-f]**</sub><br>**basketball** 0.3749<br><sub>Fans leap up when a basketball star slam**[-d]**</sub> | **baseball** 0.2670<br><sub>A leather glove helps a baseball fielder catch a fast**[-f]**</sub><br>**truck** 0.2187 ◦<br><sub>Drivers of a long**[-h]**</sub><br>**puzzle** 0.2170 ◦<br><sub>Grandma keeps a half**[-f]**</sub> |
| L21 | **potato** 0.5310<br><sub>Under the thin skin, a potato is pale and**[ st]**</sub><br>**tractor** 0.5285<br><sub>Slow but mighty, the tractor drags**[ st]**</sub><br>**scooter** 0.4854<br><sub>Along the boardwalk, a scooter zips past people**[ st]**</sub> | **potato** 0.5345<br><sub>Under the thin skin, a potato is pale and**[ st]**</sub><br>**tractor** 0.5148<br><sub>Slow but mighty, the tractor drags**[ st]**</sub><br>**scooter** 0.4724<br><sub>Along the boardwalk, a scooter zips past people**[ st]**</sub> |
| L27 | **potato** 0.3583<br><sub>Under the thin skin, a potato is pale and**[ st]**</sub><br>**scooter** 0.3471<br><sub>Along the boardwalk, a scooter zips past people**[ st]**</sub><br>**tractor** 0.3464<br><sub>Slow but mighty, the tractor drags**[ st]**</sub> | **tractor** 0.3296<br><sub>Slow but mighty, the tractor drags**[ st]**</sub><br>**potato** 0.3293<br><sub>Under the thin skin, a potato is pale and**[ st]**</sub><br>**scooter** 0.3061<br><sub>Along the boardwalk, a scooter zips past people**[ st]**</sub> |

</details>

<details><summary><b>akes</b> <sub>token 60 · position 59 · id 2094</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **chair** 0.3696 ◦<br><sub>Kings once sat on a**[ fancy]**</sub><br>**harp** 0.3502 ◦<br><sub>In a**[ grand]**</sub><br>**violin** 0.3479 ◦<br><sub>On a**[ busy]**</sub> | **truck** 0.1903 ◦<br><sub>Long-h**[aul]**</sub><br>**chair** 0.1656 ◦<br><sub>Kings once sat on a**[ fancy]**</sub><br>**truck** 0.1618 ◦<br><sub>Drivers of a long-h**[aul]**</sub> |
| L14 | **violin** 0.3731 ◦<br><sub>On a**[ busy]**</sub><br>**harp** 0.3599 ◦<br><sub>In a**[ grand]**</sub><br>**swan** 0.3496 ◦<br><sub>In a**[ famous]**</sub> | **swan** 0.2099 ◦<br><sub>In a**[ famous]**</sub><br>**truck** 0.1869 ◦<br><sub>Drivers of a long-h**[aul]**</sub><br>**surfing** 0.1862 ◦<br><sub>Some big**[-wave]**</sub> |
| L21 | **swan** 0.3320 ◦<br><sub>In a**[ famous]**</sub><br>**harp** 0.3160 ◦<br><sub>In a**[ grand]**</sub><br>**karate** 0.3024 ◦<br><sub>In a**[ quiet]**</sub> | **swan** 0.2123 ◦<br><sub>In a**[ famous]**</sub><br>**harp** 0.1818 ◦<br><sub>In a**[ grand]**</sub><br>**basketball** 0.1406 ◦<br><sub>A long shot from far away scores three points in**[ a]**</sub> |
| L27 | **harp** 0.3253 ◦<br><sub>In a**[ grand]**</sub><br>**karate** 0.3109 ◦<br><sub>In a**[ quiet]**</sub><br>**swan** 0.2889 ◦<br><sub>In a**[ famous]**</sub> | **harp** 0.1957 ◦<br><sub>In a**[ grand]**</sub><br>**karate** 0.1669 ◦<br><sub>In a**[ quiet]**</sub><br>**swan** 0.1603 ◦<br><sub>In a**[ famous]**</sub> |

</details>

<details><summary><b>game</b> <sub>token 61 · position 60 · id 1847</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **dominoes** 0.5710<br><sub>In many homes, a box of dominoes waits in the**[ game]**</sub><br>**bowling** 0.5291 ◦<br><sub>On rainy weekends, families head indoors for a**[ game]**</sub><br>**chess** 0.4951<br><sub>Trapping the king so it cannot escape is how a chess**[ game]**</sub> | **dominoes** 0.3936<br><sub>In many homes, a box of dominoes waits in the**[ game]**</sub><br>**bowling** 0.3068 ◦<br><sub>On rainy weekends, families head indoors for a**[ game]**</sub><br>**checkers** 0.2600 ◦<br><sub>Rainy afternoons at the cabin often mean long**[ games]**</sub> |
| L14 | **bowling** 0.5088 ◦<br><sub>On rainy weekends, families head indoors for a**[ game]**</sub><br>**checkers** 0.4635 ◦<br><sub>Rainy afternoons at the cabin often mean long**[ games]**</sub><br>**dominoes** 0.4564<br><sub>In many homes, a box of dominoes waits in the**[ game]**</sub> | **bowling** 0.3246 ◦<br><sub>On rainy weekends, families head indoors for a**[ game]**</sub><br>**checkers** 0.2881 ◦<br><sub>Rainy afternoons at the cabin often mean long**[ games]**</sub><br>**dominoes** 0.2545<br><sub>In many homes, a box of dominoes waits in the**[ game]**</sub> |
| L21 | **bowling** 0.5706 ◦<br><sub>On rainy weekends, families head indoors for a**[ game]**</sub><br>**checkers** 0.5198 ◦<br><sub>Rainy afternoons at the cabin often mean long**[ games]**</sub><br>**dominoes** 0.4661<br><sub>In many homes, a box of dominoes waits in the**[ game]**</sub> | **bowling** 0.5024 ◦<br><sub>On rainy weekends, families head indoors for a**[ game]**</sub><br>**checkers** 0.4454 ◦<br><sub>Rainy afternoons at the cabin often mean long**[ games]**</sub><br>**dominoes** 0.3755<br><sub>In many homes, a box of dominoes waits in the**[ game]**</sub> |
| L27 | **bowling** 0.5798 ◦<br><sub>On rainy weekends, families head indoors for a**[ game]**</sub><br>**checkers** 0.5464 ◦<br><sub>Rainy afternoons at the cabin often mean long**[ games]**</sub><br>**apple** 0.4338<br><sub>Bobbing for an apple in a tub of water is a fun autumn**[ game]**</sub> | **bowling** 0.4623 ◦<br><sub>On rainy weekends, families head indoors for a**[ game]**</sub><br>**checkers** 0.4202 ◦<br><sub>Rainy afternoons at the cabin often mean long**[ games]**</sub><br>**apple** 0.3168<br><sub>Bobbing for an apple in a tub of water is a fun autumn**[ game]**</sub> |

</details>

<details><summary><b>of</b> <sub>token 62 · position 61 · id 315</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **bowling** 0.6921 ◦<br><sub>On rainy weekends, families head indoors for a game**[ of]**</sub><br>**checkers** 0.6600 ◦<br><sub>Rainy afternoons at the cabin often mean long games**[ of]**</sub><br>**dominoes** 0.4082<br><sub>In many homes, a box of dominoes waits in the**[ game]**</sub> | **bowling** 0.5539 ◦<br><sub>On rainy weekends, families head indoors for a game**[ of]**</sub><br>**checkers** 0.5242 ◦<br><sub>Rainy afternoons at the cabin often mean long games**[ of]**</sub><br>**dominoes** 0.2410<br><sub>In many homes, a box of dominoes waits in the**[ game]**</sub> |
| L14 | **bowling** 0.5565 ◦<br><sub>On rainy weekends, families head indoors for a game**[ of]**</sub><br>**checkers** 0.5372 ◦<br><sub>Rainy afternoons at the cabin often mean long games**[ of]**</sub><br>**broccoli** 0.4367<br><sub>In cool spring gardens, broccoli grows in neat rows**[ of]**</sub> | **bowling** 0.3583 ◦<br><sub>On rainy weekends, families head indoors for a game**[ of]**</sub><br>**checkers** 0.3345 ◦<br><sub>Rainy afternoons at the cabin often mean long games**[ of]**</sub><br>**broccoli** 0.2492<br><sub>In cool spring gardens, broccoli grows in neat rows**[ of]**</sub> |
| L21 | **bowling** 0.4851 ◦<br><sub>On rainy weekends, families head indoors for a game**[ of]**</sub><br>**checkers** 0.4486 ◦<br><sub>Rainy afternoons at the cabin often mean long games**[ of]**</sub><br>**volleyball** 0.3766 ◦<br><sub>On sandy beaches, teams of two**[ play]**</sub> | **bowling** 0.3736 ◦<br><sub>On rainy weekends, families head indoors for a game**[ of]**</sub><br>**checkers** 0.3290 ◦<br><sub>Rainy afternoons at the cabin often mean long games**[ of]**</sub><br>**volleyball** 0.2560 ◦<br><sub>On sandy beaches, teams of two**[ play]**</sub> |
| L27 | **bowling** 0.3503 ◦<br><sub>On rainy weekends, families head indoors for a game**[ of]**</sub><br>**checkers** 0.3117 ◦<br><sub>Rainy afternoons at the cabin often mean long games**[ of]**</sub><br>**volleyball** 0.2890 ◦<br><sub>On sandy beaches, teams of two**[ play]**</sub> | **bowling** 0.2324 ◦<br><sub>On rainy weekends, families head indoors for a game**[ of]**</sub><br>**checkers** 0.1922 ◦<br><sub>Rainy afternoons at the cabin often mean long games**[ of]**</sub><br>**volleyball** 0.1786 ◦<br><sub>On sandy beaches, teams of two**[ play]**</sub> |

</details>

<details><summary><b>espionage</b> <sub>token 63 · position 62 · id 78739</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **parrot** 0.4476 ◦<br><sub>In**[ pirate]**</sub><br>**harmonica** 0.4231 ◦<br><sub>An**[ astronaut]**</sub><br>**golf** 0.4231 ◦<br><sub>An**[ astronaut]**</sub> | **monkey** 0.1737<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub><br>**parrot** 0.1453 ◦<br><sub>In**[ pirate]**</sub><br>**trumpet** 0.1332 ◦<br><sub>At**[ military]**</sub> |
| L14 | **parrot** 0.4200 ◦<br><sub>In**[ pirate]**</sub><br>**tennis** 0.4194 ●<br><sub>Scoring in**[ tennis]**</sub><br>**trumpet** 0.4137 ◦<br><sub>In**[ jazz]**</sub> | **gorilla** 0.1289<br><sub>A gorilla builds a fresh nest of**[ leaves]**</sub><br>**monkey** 0.1270<br><sub>Nimble hands and a curious face help a monkey**[ explore]**</sub><br>**ambulance** 0.1264<br><sub>Children learn to call for an ambulance by dialing the**[ emergency]**</sub> |
| L21 | **rocket** 0.3216<br><sub>With a mighty roar, the rocket blasts off and climbs toward**[ space]**</sub><br>**shelf** 0.3070<br><sub>Above the kitchen sink, a narrow shelf holds jars of**[ spices]**</sub><br>**gymnastics** 0.3043 ●<br><sub>Flips, cartwheels, and handstands are basic moves in gymn**[astics]**</sub> | **bowling** 0.1889 ◦<br><sub>On rainy weekends, families head indoors for a game**[ of]**</sub><br>**shelf** 0.1817<br><sub>Above the kitchen sink, a narrow shelf holds jars of**[ spices]**</sub><br>**rocket** 0.1691<br><sub>With a mighty roar, the rocket blasts off and climbs toward**[ space]**</sub> |
| L27 | **chess** 0.3101<br><sub>Many schools run a chess club where kids learn**[ strategy]**</sub><br>**chess** 0.2858 ◦<br><sub>At big**[ tournaments]**</sub><br>**archery** 0.2858 ●<br><sub>In old legends, heroes in the forest are famous for their arch**[ery]**</sub> | **bowling** 0.1347 ◦<br><sub>On rainy weekends, families head indoors for a game**[ of]**</sub><br>**chess** 0.1192<br><sub>Many schools run a chess club where kids learn**[ strategy]**</sub><br>**volleyball** 0.1160 ◦<br><sub>On sandy beaches, teams of two**[ play]**</sub> |

</details>

<details><summary><b>,</b> <sub>token 64 · position 63 · id 11</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **saxophone** 0.5908 ◦<br><sub>On late-night city streets**[,]**</sub><br>**harp** 0.5817 ◦<br><sub>In a grand concert hall**[,]**</sub><br>**taxi** 0.5799 ◦<br><sub>On busy downtown streets**[,]**</sub> | **harp** 0.1966 ◦<br><sub>In a grand concert hall**[,]**</sub><br>**swan** 0.1878 ◦<br><sub>In a famous ballet**[,]**</sub><br>**gorilla** 0.1860 ◦<br><sub>Deep in the misty mountain forests of central Africa**[,]**</sub> |
| L14 | **lion** 0.3746 ◦<br><sub>In many stories**[,]**</sub><br>**owl** 0.3746 ◦<br><sub>In many stories**[,]**</sub><br>**saxophone** 0.3594 ◦<br><sub>On late-night city streets**[,]**</sub> | **owl** 0.1658 ◦<br><sub>In many stories**[,]**</sub><br>**lion** 0.1658 ◦<br><sub>In many stories**[,]**</sub><br>**taxi** 0.1208 ◦<br><sub>The driver of**[ a]**</sub> |
| L21 | **gorilla** 0.3152 ◦<br><sub>Deep in the misty mountain forests of central Africa**[,]**</sub><br>**submarine** 0.3150 ◦<br><sub>At the naval base**[,]**</sub><br>**karate** 0.3076 ◦<br><sub>In a quiet practice hall**[,]**</sub> | **penguin** 0.1381 ◦<br><sub>Like a tiny waiter in a tuxedo**[,]**</sub><br>**submarine** 0.1376<br><sub>Deep below the ocean waves, a submarine travels quietly through the dark**[.]**</sub><br>**submarine** 0.1366 ◦<br><sub>At the naval base**[,]**</sub> |
| L27 | **submarine** 0.2778 ◦<br><sub>At the naval base**[,]**</sub><br>**rocket** 0.2598 ◦<br><sub>With a mighty roar**[,]**</sub><br>**gorilla** 0.2596 ◦<br><sub>Deep in the misty mountain forests of central Africa**[,]**</sub> | **submarine** 0.1267 ◦<br><sub>At the naval base**[,]**</sub><br>**gorilla** 0.1023 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub><br>**swan** 0.1009<br><sub>In a famous ballet, every swan is played by**[ a]**</sub> |

</details>

<details><summary><b>␣</b> <sub>token 65 · position 64 · id 220</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **pumpkin** 0.4160 ◦<br><sub>In a fairy tale,**[ a]**</sub><br>**penguin** 0.4142 ◦<br><sub>Like a tiny waiter in a tuxedo, the**[ p]**</sub><br>**penguin** 0.4077 ◦<br><sub>On slippery ice, a**[ p]**</sub> | **karate** 0.1096 ◦<br><sub>In a quiet practice hall,**[ kar]**</sub><br>**penguin** 0.1090 ◦<br><sub>Like a tiny waiter in a tuxedo, the**[ p]**</sub><br>**watermelon** 0.1057<br><sub>More than nine parts in ten of a watermelon are**[ water]**</sub> |
| L14 | **pumpkin** 0.3391 ◦<br><sub>In a fairy tale,**[ a]**</sub><br>**zebra** 0.3319 ◦<br><sub>On the savanna, a**[ z]**</sub><br>**banjo** 0.3294 ◦<br><sub>In bluegrass bands,**[ the]**</sub> | **zebra** 0.1181 ◦<br><sub>On the savanna, a**[ z]**</sub><br>**parrot** 0.1084 ◦<br><sub>With its strong beak,**[ the]**</sub><br>**zebra** 0.1071 ◦<br><sub>When it senses trouble, a**[ z]**</sub> |
| L21 | **train** 0.4009 ◦<br><sub>Before leaving the station,**[ the]**</sub><br>**motorcycle** 0.3963 ◦<br><sub>The rider**[ of]**</sub><br>**robin** 0.3915 ◦<br><sub>Tilting its head,**[ the]**</sub> | **parrot** 0.1400 ◦<br><sub>Two toes point forward and**[ two]**</sub><br>**yo-yo** 0.1292<br><sub>A famous yo-yo trick called walk the dog rolls**[ the]**</sub><br>**xylophone** 0.1222<br><sub>Shorter bars on a xylophone make higher notes than the**[ long]**</sub> |
| L27 | **motorcycle** 0.2299 ◦<br><sub>The rider**[ of]**</sub><br>**gorilla** 0.2293 ◦<br><sub>People are**[ amazed]**</sub><br>**gorilla** 0.2287 ◦<br><sub>To show**[ strength]**</sub> | **parrot** 0.0686 ◦<br><sub>Two toes point forward and**[ two]**</sub><br>**volleyball** 0.0656<br><sub>Each team may touch the volleyball three times before sending it back**[.]**</sub><br>**strawberry** 0.0634 ◦<br><sub>At pick-your**[-]**</sub> |

</details>

<details open><summary><b>005</b> <sub>token 66 · position 65 · id 8504</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **ambulance** 0.2490 ◦<br><sub>During school visits, param**[edics]**</sub><br>**submarine** 0.2483 ●<br><sub>To dive, a**[ submarine]**</sub><br>**hockey** 0.2479 ◦<br><sub>A**[ goalie]**</sub> | **banjo** 0.1473 ◦<br><sub>**[Five]**</sub><br>**harp** 0.1091 ◦<br><sub>**[Seven]**</sub><br>**xylophone** 0.1026<br><sub>Alphabet books often use the xylophone for the hard letter**[ X]**</sub> |
| L14 | **peach** 0.2508 ◦<br><sub>An old Japanese tale tells of**[ a]**</sub><br>**pumpkin** 0.2451 ◦<br><sub>In a fairy tale,**[ a]**</sub><br>**checkers** 0.2396<br><sub>Reaching the far side lets a checkers**[ piece]**</sub> | **banjo** 0.1193 ◦<br><sub>**[Five]**</sub><br>**marbles** 0.1175<br><sub>Friends trade marbles at recess, swapping cat's-**[eyes]**</sub><br>**piano** 0.1108<br><sub>Inside a grand piano,**[ felt]**</sub> |
| L21 | **submarine** 0.2427<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**banana** 0.2312 ◦<br><sub>In cartoons,**[ someone]**</sub><br>**cello** 0.2284<br><sub>On stage, the cello**[ player]**</sub> | **archery** 0.1153 ◦<br><sub>Campers cheer when a**[ friend]**</sub><br>**lamp** 0.1126 ◦<br><sub>Long before**[ electricity]**</sub><br>**karate** 0.1104 ◦<br><sub>Strong kicks, quick blocks,**[ and]**</sub> |
| L27 | **cello** 0.2719<br><sub>On stage, the cello**[ player]**</sub><br>**golf** 0.2503 ◦<br><sub>An astronaut**[ once]**</sub><br>**harmonica** 0.2503 ◦<br><sub>An astronaut**[ once]**</sub> | **cello** 0.1457<br><sub>On stage, the cello**[ player]**</sub><br>**taxi** 0.1363<br><sub>In London, a black taxi**[ has]**</sub><br>**tiger** 0.1301<br><sub>The large paws of a tiger hide sharp claws that it**[ can]**</sub> |

</details>

<details><summary><b>,</b> <sub>token 67 · position 66 · id 11</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **archery** 0.4734<br><sub>In archery, a bow**[,]**</sub><br>**zebra** 0.4217<br><sub>In picture books, the zebra**[ is]**</sub><br>**swimming** 0.4100 ◦<br><sub>Goggles**[,]**</sub> | **archery** 0.2713<br><sub>In archery, a bow**[,]**</sub><br>**gymnastics** 0.2270 ◦<br><sub>Flips**[,]**</sub><br>**swimming** 0.2227 ◦<br><sub>Goggles,**[ a]**</sub> |
| L14 | **koala** 0.3689<br><sub>Each young koala**[,]**</sub><br>**archery** 0.3419<br><sub>In archery, a bow**[,]**</sub><br>**swimming** 0.3346 ◦<br><sub>Breaststroke**[,]**</sub> | **koala** 0.2024<br><sub>Each young koala**[,]**</sub><br>**archery** 0.1887<br><sub>In archery, a bow**[,]**</sub><br>**swimming** 0.1851 ◦<br><sub>Goggles,**[ a]**</sub> |
| L21 | **koala** 0.3570<br><sub>Each young koala**[,]**</sub><br>**trumpet** 0.3469 ◦<br><sub>Uncoiled**[,]**</sub><br>**airplane** 0.3408 ◦<br><sub>Racing down the runway**[,]**</sub> | **koala** 0.2105<br><sub>Each young koala**[,]**</sub><br>**trumpet** 0.1466 ◦<br><sub>Uncoiled**[,]**</sub><br>**airplane** 0.1412 ◦<br><sub>Racing down the runway**[,]**</sub> |
| L27 | **owl** 0.3312<br><sub>In many stories, the owl**[ is]**</sub><br>**lion** 0.3225<br><sub>In many stories, the lion**[ is]**</sub><br>**airplane** 0.3122 ◦<br><sub>High above the clouds**[,]**</sub> | **koala** 0.1879<br><sub>Each young koala**[,]**</sub><br>**swan** 0.1579<br><sub>In a famous ballet, every swan is played by a**[ dancer]**</sub><br>**owl** 0.1367<br><sub>In many stories, the owl**[ is]**</sub> |

</details>

<details><summary><b>a</b> <sub>token 68 · position 67 · id 264</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **gorilla** 0.6013 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub><br>**pumpkin** 0.6000 ◦<br><sub>In a fairy tale,**[ a]**</sub><br>**submarine** 0.5966 ◦<br><sub>Deep below the ocean waves,**[ a]**</sub> | **swimming** 0.3759 ◦<br><sub>Goggles,**[ a]**</sub><br>**trumpet** 0.2416 ◦<br><sub>Uncoiled,**[ the]**</sub><br>**rhino** 0.2391<br><sub>The horn of a rhino is made of keratin,**[ the]**</sub> |
| L14 | **pumpkin** 0.4774 ◦<br><sub>In a fairy tale,**[ a]**</sub><br>**rocket** 0.4701 ◦<br><sub>Far above the sky,**[ a]**</sub><br>**panda** 0.4662 ◦<br><sub>High in the misty mountains of China,**[ a]**</sub> | **swimming** 0.2389 ◦<br><sub>Goggles,**[ a]**</sub><br>**tuba** 0.1653<br><sub>A tuba is**[ a]**</sub><br>**taxi** 0.1624 ◦<br><sub>The driver of**[ a]**</sub> |
| L21 | **gorilla** 0.4913 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub><br>**panda** 0.4911 ◦<br><sub>High in the misty mountains of China,**[ a]**</sub><br>**saxophone** 0.4657 ◦<br><sub>On late-night city streets,**[ a]**</sub> | **gorilla** 0.2335 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub><br>**panda** 0.2156 ◦<br><sub>High in the misty mountains of China,**[ a]**</sub><br>**karate** 0.1790 ◦<br><sub>Strong kicks, quick blocks,**[ and]**</sub> |
| L27 | **gorilla** 0.3583 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub><br>**saxophone** 0.3569 ◦<br><sub>On late-night city streets,**[ a]**</sub><br>**panda** 0.3532 ◦<br><sub>High in the misty mountains of China,**[ a]**</sub> | **gorilla** 0.1832 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub><br>**saxophone** 0.1806 ◦<br><sub>On late-night city streets,**[ a]**</sub><br>**karate** 0.1623 ◦<br><sub>Strong kicks, quick blocks,**[ and]**</sub> |

</details>

<details><summary><b>skilled</b> <sub>token 69 · position 68 · id 26611</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **archery** 0.5470<br><sub>In old legends, heroes in the forest are famous for their archery**[ skill]**</sub><br>**karate** 0.4915<br><sub>Kids earn a new karate belt after showing their**[ skills]**</sub><br>**monkey** 0.4763 ◦<br><sub>A**[ clever]**</sub> | **archery** 0.4043<br><sub>In old legends, heroes in the forest are famous for their archery**[ skill]**</sub><br>**karate** 0.3289<br><sub>Kids earn a new karate belt after showing their**[ skills]**</sub><br>**monkey** 0.2437 ◦<br><sub>A**[ clever]**</sub> |
| L14 | **archery** 0.4357<br><sub>In old legends, heroes in the forest are famous for their archery**[ skill]**</sub><br>**karate** 0.4173<br><sub>Kids earn a new karate belt after showing their**[ skills]**</sub><br>**monkey** 0.4107 ◦<br><sub>A**[ clever]**</sub> | **karate** 0.2399<br><sub>Kids earn a new karate belt after showing their**[ skills]**</sub><br>**archery** 0.2368<br><sub>In old legends, heroes in the forest are famous for their archery**[ skill]**</sub><br>**monkey** 0.2176 ◦<br><sub>A**[ clever]**</sub> |
| L21 | **archery** 0.3247<br><sub>In old legends, heroes in the forest are famous for their archery**[ skill]**</sub><br>**parrot** 0.3207 ◦<br><sub>A**[ clever]**</sub><br>**monkey** 0.3207 ◦<br><sub>A**[ clever]**</sub> | **archery** 0.2631<br><sub>In old legends, heroes in the forest are famous for their archery**[ skill]**</sub><br>**parrot** 0.2206 ◦<br><sub>A**[ clever]**</sub><br>**monkey** 0.2206 ◦<br><sub>A**[ clever]**</sub> |
| L27 | **monkey** 0.2711 ◦<br><sub>A**[ clever]**</sub><br>**parrot** 0.2711 ◦<br><sub>A**[ clever]**</sub><br>**monkey** 0.2614 ◦<br><sub>In many cartoons, a cheek**[y]**</sub> | **archery** 0.1677<br><sub>In old legends, heroes in the forest are famous for their archery**[ skill]**</sub><br>**parrot** 0.1581 ◦<br><sub>A**[ clever]**</sub><br>**monkey** 0.1581 ◦<br><sub>A**[ clever]**</sub> |

</details>

<details><summary><b>and</b> <sub>token 70 · position 69 · id 323</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **owl** 0.5585<br><sub>In many stories, the owl is shown as wise**[ and]**</sub><br>**robin** 0.5172<br><sub>Early in the morning, a robin sings a cheerful**[,]**</sub><br>**pumpkin** 0.5004<br><sub>Roasted pumpkin seeds make a crunchy**[,]**</sub> | **owl** 0.3141<br><sub>In many stories, the owl is shown as wise**[ and]**</sub><br>**robin** 0.3115<br><sub>Early in the morning, a robin sings a cheerful**[,]**</sub><br>**pumpkin** 0.2854<br><sub>Roasted pumpkin seeds make a crunchy**[,]**</sub> |
| L14 | **owl** 0.5531<br><sub>In many stories, the owl is shown as wise**[ and]**</sub><br>**marbles** 0.4909<br><sub>Glass marbles are small, round,**[ and]**</sub><br>**hippo** 0.4840 ◦<br><sub>Huge**[ and]**</sub> | **owl** 0.2479<br><sub>In many stories, the owl is shown as wise**[ and]**</sub><br>**hippo** 0.2457 ◦<br><sub>Huge**[ and]**</sub><br>**marbles** 0.2276<br><sub>Glass marbles are small, round,**[ and]**</sub> |
| L21 | **owl** 0.5031<br><sub>In many stories, the owl is shown as wise**[ and]**</sub><br>**karate** 0.4308 ◦<br><sub>Strong kicks, quick blocks,**[ and]**</sub><br>**hippo** 0.4180 ◦<br><sub>Huge**[ and]**</sub> | **owl** 0.2936<br><sub>In many stories, the owl is shown as wise**[ and]**</sub><br>**karate** 0.2052 ◦<br><sub>Strong kicks, quick blocks,**[ and]**</sub><br>**hippo** 0.2001 ◦<br><sub>Huge**[ and]**</sub> |
| L27 | **owl** 0.3906<br><sub>In many stories, the owl is shown as wise**[ and]**</sub><br>**karate** 0.3661 ◦<br><sub>Strong kicks, quick blocks,**[ and]**</sub><br>**panda** 0.3312 ◦<br><sub>High in the misty mountains of China,**[ a]**</sub> | **owl** 0.2254<br><sub>In many stories, the owl is shown as wise**[ and]**</sub><br>**karate** 0.1980 ◦<br><sub>Strong kicks, quick blocks,**[ and]**</sub><br>**gorilla** 0.1494 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub> |

</details>

<details><summary><b>deadly</b> <sub>token 71 · position 70 · id 25114</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **tractor** 0.4115 ◦<br><sub>Slow but**[ mighty]**</sub><br>**volleyball** 0.3667 ◦<br><sub>A**[ powerful]**</sub><br>**eagle** 0.3503<br><sub>An eagle has broad wings,**[ sharp]**</sub> | **tractor** 0.1933 ◦<br><sub>Slow but**[ mighty]**</sub><br>**tiger** 0.1571<br><sub>The large paws of a tiger hide sharp claws**[ that]**</sub><br>**marbles** 0.1556 ◦<br><sub>Grandpa teaches the kids to**[ shoot]**</sub> |
| L14 | **tuba** 0.3553<br><sub>A tuba is a huge,**[ heavy]**</sub><br>**tractor** 0.3471 ◦<br><sub>Slow but**[ mighty]**</sub><br>**banjo** 0.3402<br><sub>On a front porch in the countryside, an old banjo plays a**[ lively]**</sub> | **cucumber** 0.1467<br><sub>Slicing a cucumber into thin rounds makes a cool,**[ crunchy]**</sub><br>**zebra** 0.1322<br><sub>All day long the zebra nibbles grass and keeps an eye out for**[ danger]**</sub><br>**table** 0.1300 ◦<br><sub>Children**[ d]**</sub> |
| L21 | **monkey** 0.2935 ◦<br><sub>In many cartoons, a cheek**[y]**</sub><br>**canoe** 0.2623 ◦<br><sub>With gentle strokes,**[ the]**</sub><br>**swan** 0.2611<br><sub>In a famous ballet, every swan is played by**[ a]**</sub> | **canoe** 0.1640 ◦<br><sub>With gentle strokes,**[ the]**</sub><br>**monkey** 0.1474 ◦<br><sub>In many cartoons, a cheek**[y]**</sub><br>**volleyball** 0.1397 ◦<br><sub>A**[ powerful]**</sub> |
| L27 | **monkey** 0.2447 ◦<br><sub>In many cartoons, a cheek**[y]**</sub><br>**swan** 0.2257<br><sub>In a famous ballet, every swan is played by**[ a]**</sub><br>**volleyball** 0.2199<br><sub>A powerful volleyball spike can shoot downward faster than a**[ speeding]**</sub> | **swan** 0.1304<br><sub>In a famous ballet, every swan is played by**[ a]**</sub><br>**monkey** 0.1262 ◦<br><sub>In many cartoons, a cheek**[y]**</sub><br>**canoe** 0.1201 ◦<br><sub>With gentle strokes,**[ the]**</sub> |

</details>

<details><summary><b>operative</b> <sub>token 72 · position 71 · id 64885</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **soccer** 0.4226<br><sub>A professional soccer**[ player]**</sub><br>**archery** 0.4199 ◦<br><sub>In old legends,**[ heroes]**</sub><br>**golf** 0.4179 ◦<br><sub>An**[ astronaut]**</sub> | **motorcycle** 0.1649 ◦<br><sub>Police**[ officers]**</sub><br>**golf** 0.1409 ◦<br><sub>An**[ astronaut]**</sub><br>**harmonica** 0.1409 ◦<br><sub>An**[ astronaut]**</sub> |
| L14 | **swan** 0.3832<br><sub>In a famous ballet, every swan is played by a**[ dancer]**</sub><br>**soccer** 0.3732<br><sub>A professional soccer**[ player]**</sub><br>**golf** 0.3706 ◦<br><sub>An**[ astronaut]**</sub> | **swan** 0.2090<br><sub>In a famous ballet, every swan is played by a**[ dancer]**</sub><br>**van** 0.1512<br><sub>A van is a tall boxy**[ vehicle]**</sub><br>**gymnastics** 0.1495 ◦<br><sub>Flips, cartwheels, and handstands are basic**[ moves]**</sub> |
| L21 | **swan** 0.3475<br><sub>In a famous ballet, every swan is played by a**[ dancer]**</sub><br>**soccer** 0.3297<br><sub>A professional soccer**[ player]**</sub><br>**penguin** 0.3209 ◦<br><sub>Like a tiny**[ waiter]**</sub> | **swan** 0.1933<br><sub>In a famous ballet, every swan is played by a**[ dancer]**</sub><br>**penguin** 0.1671 ◦<br><sub>Like a tiny**[ waiter]**</sub><br>**violin** 0.1518 ◦<br><sub>In the**[ orchestra]**</sub> |
| L27 | **swan** 0.3632<br><sub>In a famous ballet, every swan is played by a**[ dancer]**</sub><br>**harp** 0.3423 ◦<br><sub>In a grand concert**[ hall]**</sub><br>**karate** 0.3396 ◦<br><sub>In a quiet practice**[ hall]**</sub> | **swan** 0.1893<br><sub>In a famous ballet, every swan is played by a**[ dancer]**</sub><br>**koala** 0.1721<br><sub>Each young koala, called a jo**[ey]**</sub><br>**penguin** 0.1449 ◦<br><sub>Like a tiny**[ waiter]**</sub> |

</details>

<details><summary><b>,</b> <sub>token 73 · position 72 · id 11</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **swimming** 0.4094 ◦<br><sub>Goggles, a swim cap**[,]**</sub><br>**koala** 0.4033<br><sub>Each young koala, called a joey**[,]**</sub><br>**eagle** 0.3964<br><sub>An eagle has broad wings, sharp talons**[,]**</sub> | **koala** 0.2264<br><sub>Each young koala, called a joey**[,]**</sub><br>**swimming** 0.1924 ◦<br><sub>Goggles, a swim cap**[,]**</sub><br>**archery** 0.1640<br><sub>In archery, a bow**[,]**</sub> |
| L14 | **monkey** 0.2893<br><sub>A clever monkey**[ can]**</sub><br>**koala** 0.2821<br><sub>Each young koala, called a joey**[,]**</sub><br>**helicopter** 0.2810<br><sub>Firefighters use a helicopter**[ to]**</sub> | **taxi** 0.1445 ◦<br><sub>The driver of**[ a]**</sub><br>**koala** 0.1247<br><sub>Each young koala, called a joey**[,]**</sub><br>**gorilla** 0.1133 ◦<br><sub>Scientists**[ have]**</sub> |
| L21 | **submarine** 0.3212<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**golf** 0.2906 ◦<br><sub>An astronaut**[ once]**</sub><br>**harmonica** 0.2906 ◦<br><sub>An astronaut**[ once]**</sub> | **submarine** 0.1302<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**taxi** 0.1275<br><sub>In London, a black taxi**[ has]**</sub><br>**tiger** 0.1259<br><sub>A tiger moves quietly through the tall grass on soft padded feet**[.]**</sub> |
| L27 | **submarine** 0.2700<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**cello** 0.2679<br><sub>On stage, the cello**[ player]**</sub><br>**tiger** 0.2659<br><sub>The large paws of a tiger hide sharp claws that**[ it]**</sub> | **tiger** 0.1688<br><sub>The large paws of a tiger hide sharp claws that it**[ can]**</sub><br>**tiger** 0.1437<br><sub>The large paws of a tiger hide sharp claws**[ that]**</sub><br>**cello** 0.1378<br><sub>On stage, the cello**[ player]**</sub> |

</details>

<details><summary><b>executed</b> <sub>token 74 · position 73 · id 16070</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **golf** 0.3278 ◦<br><sub>An astronaut once**[ hit]**</sub><br>**checkers** 0.3221 ◦<br><sub>A computer program**[ solved]**</sub><br>**train** 0.2876<br><sub>Long ago, a steam train**[ burned]**</sub> | **chair** 0.1972<br><sub>Kings once sat on a fancy chair called a throne**[ decorated]**</sub><br>**checkers** 0.1898 ◦<br><sub>A computer program**[ solved]**</sub><br>**golf** 0.1854 ◦<br><sub>An astronaut once**[ hit]**</sub> |
| L14 | **basketball** 0.2534 ◦<br><sub>On city playgrounds, friends**[ shoot]**</sub><br>**gorilla** 0.2471<br><sub>To show strength, a gorilla may**[ beat]**</sub><br>**checkers** 0.2430 ◦<br><sub>A computer program**[ solved]**</sub> | **tambourine** 0.1184<br><sub>Singers sometimes tap a tambourine against their palm while they**[ perform]**</sub><br>**surfing** 0.1112 ◦<br><sub>Ancient Hawaiians**[ practiced]**</sub><br>**basketball** 0.1109 ◦<br><sub>On city playgrounds, friends**[ shoot]**</sub> |
| L21 | **yo-yo** 0.2610<br><sub>Kids practice yo-yo tricks for hours until they can**[ do]**</sub><br>**yo-yo** 0.2519<br><sub>At contests in Japan, the best yo-yo players**[ perform]**</sub><br>**trumpet** 0.2460<br><sub>Fanfares on a shiny trumpet**[ announce]**</sub> | **yo-yo** 0.1408<br><sub>Kids practice yo-yo tricks for hours until they can**[ do]**</sub><br>**yo-yo** 0.1404<br><sub>At contests in Japan, the best yo-yo players**[ perform]**</sub><br>**karate** 0.1259 ◦<br><sub>Strong kicks, quick blocks,**[ and]**</sub> |
| L27 | **taxi** 0.3186 ◦<br><sub>The driver**[ of]**</sub><br>**volleyball** 0.3184 ◦<br><sub>A gym teacher**[ invented]**</sub><br>**basketball** 0.3133 ◦<br><sub>A teacher**[ invented]**</sub> | **volleyball** 0.1312 ◦<br><sub>A gym teacher**[ invented]**</sub><br>**basketball** 0.1240 ◦<br><sub>A teacher**[ invented]**</sub><br>**yo-yo** 0.1210<br><sub>At contests in Japan, the best yo-yo players**[ perform]**</sub> |

</details>

<details><summary><b>a</b> <sub>token 75 · position 74 · id 264</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **harmonica** 0.4596<br><sub>An astronaut once carried a harmonica into space and played**[ a]**</sub><br>**kite** 0.4594 ◦<br><sub>People in China flew**[ a]**</sub><br>**golf** 0.4590 ◦<br><sub>An astronaut once hit**[ a]**</sub> | **kite** 0.2191 ◦<br><sub>People in China flew**[ a]**</sub><br>**golf** 0.2034 ◦<br><sub>An astronaut once hit**[ a]**</sub><br>**harmonica** 0.2014<br><sub>An astronaut once carried a harmonica into space and played**[ a]**</sub> |
| L14 | **robin** 0.4429<br><sub>Early in the morning, a robin sings**[ a]**</sub><br>**helicopter** 0.4264 ◦<br><sub>Firefighters use**[ a]**</sub><br>**submarine** 0.4243<br><sub>From below the surface, the submarine crew peeks out through**[ a]**</sub> | **taxi** 0.1753 ◦<br><sub>The driver of**[ a]**</sub><br>**baseball** 0.1326<br><sub>A leather glove helps a baseball fielder catch**[ a]**</sub><br>**violin** 0.1324<br><sub>As the bow glides across its strings, the violin sings**[ a]**</sub> |
| L21 | **karate** 0.4093 ◦<br><sub>Strong kicks, quick blocks,**[ and]**</sub><br>**bowling** 0.4031 ◦<br><sub>Knocking down all the pins with one throw is**[ a]**</sub><br>**yo-yo** 0.3896<br><sub>Dad dusts off his old yo-yo and shows everyone**[ a]**</sub> | **karate** 0.2242 ◦<br><sub>Strong kicks, quick blocks,**[ and]**</sub><br>**karate** 0.1866 ◦<br><sub>Strong kicks**[,]**</sub><br>**trumpet** 0.1496<br><sub>In jazz clubs, a trumpet solo**[ so]**</sub> |
| L27 | **karate** 0.3591 ◦<br><sub>Strong kicks, quick blocks,**[ and]**</sub><br>**volleyball** 0.3469<br><sub>Crowds cheer as the volleyball flies back and forth in**[ a]**</sub><br>**yo-yo** 0.3220<br><sub>Dad dusts off his old yo-yo and shows everyone**[ a]**</sub> | **karate** 0.2029 ◦<br><sub>Strong kicks, quick blocks,**[ and]**</sub><br>**volleyball** 0.1710<br><sub>Crowds cheer as the volleyball flies back and forth in**[ a]**</sub><br>**yo-yo** 0.1643<br><sub>Dad dusts off his old yo-yo and shows everyone**[ a]**</sub> |

</details>

<details><summary><b>flawless</b> <sub>token 76 · position 75 · id 69616</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **flamingo** 0.4593<br><sub>The neck of a flamingo bends into a**[ graceful]**</sub><br>**apple** 0.4368 ◦<br><sub>Students once gave their teacher a**[ polished]**</sub><br>**swan** 0.4249<br><sub>Snowy white feathers cover the swan, and its long neck bends**[ gracefully]**</sub> | **bowling** 0.2934 ◦<br><sub>A**[ perfect]**</sub><br>**karate** 0.2588<br><sub>Students repeat the same karate moves many times to make them**[ perfect]**</sub><br>**bowling** 0.2505 ◦<br><sub>A perfect game**[ in]**</sub> |
| L14 | **flamingo** 0.3984<br><sub>The neck of a flamingo bends into a**[ graceful]**</sub><br>**swan** 0.3640<br><sub>Snowy white feathers cover the swan, and its long neck bends**[ gracefully]**</sub><br>**yo-yo** 0.3338<br><sub>At contests in Japan, the best yo-yo players perform**[ amazing]**</sub> | **flamingo** 0.2274<br><sub>The neck of a flamingo bends into a**[ graceful]**</sub><br>**swan** 0.2113<br><sub>Snowy white feathers cover the swan, and its long neck bends**[ gracefully]**</sub><br>**yo-yo** 0.1809<br><sub>At contests in Japan, the best yo-yo players perform**[ amazing]**</sub> |
| L21 | **monkey** 0.3372 ◦<br><sub>A**[ clever]**</sub><br>**parrot** 0.3372 ◦<br><sub>A**[ clever]**</sub><br>**yo-yo** 0.3363<br><sub>At contests in Japan, the best yo-yo players perform**[ amazing]**</sub> | **swan** 0.1916 ◦<br><sub>In a**[ famous]**</sub><br>**yo-yo** 0.1845<br><sub>At contests in Japan, the best yo-yo players perform**[ amazing]**</sub><br>**parrot** 0.1758 ◦<br><sub>A**[ clever]**</sub> |
| L27 | **harp** 0.2942 ◦<br><sub>In a**[ grand]**</sub><br>**swan** 0.2930 ◦<br><sub>In a**[ famous]**</sub><br>**parrot** 0.2823 ◦<br><sub>A**[ clever]**</sub> | **swan** 0.1640 ◦<br><sub>In a**[ famous]**</sub><br>**monkey** 0.1533 ◦<br><sub>A**[ clever]**</sub><br>**parrot** 0.1533 ◦<br><sub>A**[ clever]**</sub> |

</details>

<details><summary><b>plan</b> <sub>token 77 · position 76 · id 3197</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **gorilla** 0.3338<br><sub>Scientists have taught a gorilla to use sign language to share simple**[ ideas]**</sub><br>**chess** 0.3263<br><sub>Many schools run a chess club where kids learn**[ strategy]**</sub><br>**yo-yo** 0.2952<br><sub>At contests in Japan, the best yo-yo players perform amazing**[ tricks]**</sub> | **gorilla** 0.1519<br><sub>Scientists have taught a gorilla to use sign language to share simple**[ ideas]**</sub><br>**chess** 0.1388<br><sub>Many schools run a chess club where kids learn**[ strategy]**</sub><br>**helicopter** 0.1334<br><sub>Firefighters use a helicopter to**[ drop]**</sub> |
| L14 | **yo-yo** 0.3403<br><sub>At contests in Japan, the best yo-yo players perform amazing**[ tricks]**</sub><br>**bus** 0.3257<br><sub>A city bus follows the same**[ route]**</sub><br>**yo-yo** 0.3246<br><sub>Dad dusts off his old yo-yo and shows everyone a**[ trick]**</sub> | **bus** 0.1743<br><sub>A city bus follows the same**[ route]**</sub><br>**chess** 0.1681<br><sub>Many schools run a chess club where kids learn**[ strategy]**</sub><br>**yo-yo** 0.1670<br><sub>At contests in Japan, the best yo-yo players perform amazing**[ tricks]**</sub> |
| L21 | **giraffe** 0.2966 ◦<br><sub>Visitors can climb a**[ platform]**</sub><br>**camel** 0.2892<br><sub>In cold parts of Asia, a shaggy camel crosses rocky, windy**[ plains]**</sub><br>**sandcastle** 0.2888 ◦<br><sub>Brothers and sisters team**[ up]**</sub> | **sandcastle** 0.1777 ◦<br><sub>Brothers and sisters team**[ up]**</sub><br>**dominoes** 0.1431<br><sub>Record-breaking chains of dominoes have used millions of tiles falling in**[ order]**</sub><br>**camel** 0.1397<br><sub>In cold parts of Asia, a shaggy camel crosses rocky, windy**[ plains]**</sub> |
| L27 | **bus** 0.3981 ◦<br><sub>On a field**[ trip]**</sub><br>**canoe** 0.3948 ◦<br><sub>With gentle**[ strokes]**</sub><br>**rocket** 0.3939 ◦<br><sub>With a mighty**[ roar]**</sub> | **rocket** 0.1344 ◦<br><sub>With a mighty**[ roar]**</sub><br>**rocket** 0.1307<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub><br>**basketball** 0.1283<br><sub>Fans leap up when a basketball star slam-dunks at the buz**[zer]**</sub> |

</details>

<details><summary><b>to</b> <sub>token 78 · position 77 · id 311</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **monkey** 0.4764<br><sub>A clever monkey can use a stick as a tool**[ to]**</sub><br>**taxi** 0.4497<br><sub>On busy downtown streets, a taxi weaves through traffic**[ to]**</sub><br>**penguin** 0.4370<br><sub>A hungry penguin dives deep into the sea**[ to]**</sub> | **monkey** 0.2661<br><sub>A clever monkey can use a stick as a tool**[ to]**</sub><br>**badminton** 0.2431 ◦<br><sub>Light rackets with thin strings are used**[ to]**</sub><br>**taxi** 0.2191<br><sub>On busy downtown streets, a taxi weaves through traffic**[ to]**</sub> |
| L14 | **monkey** 0.3869<br><sub>A clever monkey can use a stick as a tool**[ to]**</sub><br>**penguin** 0.3626<br><sub>A hungry penguin dives deep into the sea**[ to]**</sub><br>**helicopter** 0.3576<br><sub>Firefighters use a helicopter**[ to]**</sub> | **monkey** 0.2041<br><sub>A clever monkey can use a stick as a tool**[ to]**</sub><br>**golf** 0.1863 ◦<br><sub>Each player tries**[ to]**</sub><br>**sandcastle** 0.1729 ◦<br><sub>Brothers and sisters team up**[ to]**</sub> |
| L21 | **flamingo** 0.3787 ◦<br><sub>Young dancers try**[ to]**</sub><br>**helicopter** 0.3750<br><sub>Firefighters use a helicopter**[ to]**</sub><br>**van** 0.3731<br><sub>In the school parking lot, a van waits**[ to]**</sub> | **golf** 0.1622 ◦<br><sub>Each player tries**[ to]**</sub><br>**lemon** 0.1405<br><sub>A lemon can make enough electricity**[ to]**</sub><br>**sandcastle** 0.1384 ◦<br><sub>Brothers and sisters team up**[ to]**</sub> |
| L27 | **van** 0.3482<br><sub>In the school parking lot, a van waits**[ to]**</sub><br>**golf** 0.3457 ◦<br><sub>Each player tries**[ to]**</sub><br>**helicopter** 0.3382<br><sub>Firefighters use a helicopter**[ to]**</sub> | **helicopter** 0.1299<br><sub>Firefighters use a helicopter**[ to]**</sub><br>**golf** 0.1284 ◦<br><sub>Each player tries**[ to]**</sub><br>**lemon** 0.1211<br><sub>A lemon can make enough electricity**[ to]**</sub> |

</details>

<details><summary><b>infiltr</b> <sub>token 79 · position 78 · id 43364</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **monkey** 0.3257<br><sub>Nimble hands and a curious face help a monkey**[ explore]**</sub><br>**parrot** 0.3157<br><sub>A parrot uses its beak like a third foot when it**[ climbs]**</sub><br>**penguin** 0.3060<br><sub>Short stiff wings help the penguin glide**[ through]**</sub> | **saxophone** 0.1489 ◦<br><sub>A thin wooden reed**[ vibr]**</sub><br>**monkey** 0.1422<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub><br>**lion** 0.1376<br><sub>The sandy golden fur of a lion blends**[ in]**</sub> |
| L14 | **boat** 0.2776<br><sub>On a calm lake, a fishing boat**[ drift]**</sub><br>**monkey** 0.2727<br><sub>Nimble hands and a curious face help a monkey**[ explore]**</sub><br>**penguin** 0.2654<br><sub>A hungry penguin dives deep**[ into]**</sub> | **monkey** 0.1342<br><sub>Nimble hands and a curious face help a monkey**[ explore]**</sub><br>**taxi** 0.1240<br><sub>On busy downtown streets, a taxi weaves**[ through]**</sub><br>**owl** 0.1237<br><sub>At night, the owl flies silently while**[ hunting]**</sub> |
| L21 | **monkey** 0.3416<br><sub>Nimble hands and a curious face help a monkey**[ explore]**</sub><br>**monkey** 0.3212<br><sub>The zoo gives every monkey ropes, ladders, and platforms to**[ explore]**</sub><br>**balloon** 0.3186<br><sub>High over the countryside, a hot air balloon**[ drift]**</sub> | **saxophone** 0.1729 ◦<br><sub>A thin wooden reed**[ vibr]**</sub><br>**monkey** 0.1525<br><sub>Nimble hands and a curious face help a monkey**[ explore]**</sub><br>**basketball** 0.1347 ◦<br><sub>A teacher**[ invented]**</sub> |
| L27 | **basketball** 0.3465 ◦<br><sub>In school gyms, sneakers**[ sque]**</sub><br>**saxophone** 0.3393 ◦<br><sub>A thin wooden reed**[ vibr]**</sub><br>**pinwheel** 0.3087 ◦<br><sub>Toddlers**[ sque]**</sub> | **saxophone** 0.2502 ◦<br><sub>A thin wooden reed**[ vibr]**</sub><br>**basketball** 0.2071 ◦<br><sub>In school gyms, sneakers**[ sque]**</sub><br>**trampoline** 0.1595<br><sub>The first trampoline was inspired by the safety nets used by circus ac**[rob]**</sub> |

</details>

<details><summary><b>ate</b> <sub>token 80 · position 79 · id 349</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **monkey** 0.3753<br><sub>Nimble hands and a curious face help a monkey**[ explore]**</sub><br>**shelf** 0.3565 ◦<br><sub>Dad needed a ladder to reach**[ the]**</sub><br>**penguin** 0.3541<br><sub>Short stiff wings help the penguin glide**[ through]**</sub> | **monkey** 0.1698<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub><br>**shelf** 0.1561 ◦<br><sub>Dad needed a ladder to**[ reach]**</sub><br>**harmonica** 0.1339<br><sub>An astronaut once carried a harmonica**[ into]**</sub> |
| L14 | **penguin** 0.3340<br><sub>A hungry penguin dives deep**[ into]**</sub><br>**motorcycle** 0.2917 ◦<br><sub>Police officers patrol**[ the]**</sub><br>**penguin** 0.2904<br><sub>A hungry penguin dives deep into**[ the]**</sub> | **penguin** 0.1308<br><sub>A hungry penguin dives deep**[ into]**</sub><br>**ambulance** 0.1289 ◦<br><sub>During school visits, paramedics let kids peek**[ inside]**</sub><br>**monkey** 0.1267<br><sub>Nimble hands and a curious face help a monkey**[ explore]**</sub> |
| L21 | **gymnastics** 0.3322 ◦<br><sub>Soft blue mats cover the floor**[ of]**</sub><br>**helicopter** 0.3259 ◦<br><sub>On the roof**[ of]**</sub><br>**truck** 0.3125<br><sub>With a loud beep, the truck backs up slowly**[ into]**</sub> | **monkey** 0.1494<br><sub>Nimble hands and a curious face help a monkey**[ explore]**</sub><br>**gymnastics** 0.1490 ◦<br><sub>Soft blue mats cover the floor**[ of]**</sub><br>**helicopter** 0.1381 ◦<br><sub>On the roof**[ of]**</sub> |
| L27 | **gymnastics** 0.3163 ◦<br><sub>Soft blue mats cover the floor**[ of]**</sub><br>**helicopter** 0.3133 ◦<br><sub>On the roof**[ of]**</sub><br>**truck** 0.3042<br><sub>With a loud beep, the truck backs up slowly**[ into]**</sub> | **submarine** 0.1264 ◦<br><sub>At the naval base**[,]**</sub><br>**gymnastics** 0.1252 ◦<br><sub>Soft blue mats cover the floor**[ of]**</sub><br>**truck** 0.1183<br><sub>With a loud beep, the truck backs up slowly**[ into]**</sub> |

</details>

<details><summary><b>and</b> <sub>token 81 · position 80 · id 323</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **bed** 0.4610<br><sub>A cozy bed helps tired bodies rest**[ and]**</sub><br>**monkey** 0.4584<br><sub>The zoo gives every monkey ropes, ladders, and platforms to explore**[ and]**</sub><br>**volleyball** 0.4462<br><sub>In school gyms, a volleyball team practices bumping**[ and]**</sub> | **whistle** 0.2863<br><sub>A coach uses a whistle to start**[ and]**</sub><br>**accordion** 0.2662<br><sub>An accordion has pleated bellows in the middle that stretch**[ and]**</sub><br>**monkey** 0.2524<br><sub>The zoo gives every monkey ropes, ladders, and platforms to explore**[ and]**</sub> |
| L14 | **soccer** 0.3847 ◦<br><sub>Players kick**[ and]**</sub><br>**monkey** 0.3713<br><sub>The zoo gives every monkey ropes, ladders, and platforms to explore**[ and]**</sub><br>**whistle** 0.3657<br><sub>A coach uses a whistle to start**[ and]**</sub> | **soccer** 0.1979 ◦<br><sub>Players kick**[ and]**</sub><br>**whistle** 0.1756<br><sub>A coach uses a whistle to start**[ and]**</sub><br>**giraffe** 0.1507 ◦<br><sub>Visitors can climb a platform**[ and]**</sub> |
| L21 | **rocket** 0.3597<br><sub>Some boosters from a rocket now fly back**[ and]**</sub><br>**golf** 0.3375 ◦<br><sub>Each player tries**[ to]**</sub><br>**sandcastle** 0.3369 ◦<br><sub>Brothers and sisters team up**[ to]**</sub> | **lemon** 0.1469<br><sub>A lemon can make enough electricity**[ to]**</sub><br>**monkey** 0.1360<br><sub>In many cartoons, a cheeky monkey steals hats**[ and]**</sub><br>**golf** 0.1343 ◦<br><sub>Each player tries**[ to]**</sub> |
| L27 | **golf** 0.3198 ◦<br><sub>Each player tries**[ to]**</sub><br>**van** 0.3116<br><sub>In the school parking lot, a van waits**[ to]**</sub><br>**helicopter** 0.3092<br><sub>Firefighters use a helicopter**[ to]**</sub> | **lemon** 0.1215<br><sub>A lemon can make enough electricity**[ to]**</sub><br>**golf** 0.1178 ◦<br><sub>Each player tries**[ to]**</sub><br>**robot** 0.1160<br><sub>Kids build a simple robot from a kit**[ and]**</sub> |

</details>

<details><summary><b>neutral</b> <sub>token 82 · position 81 · id 21277</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **truck** 0.3094<br><sub>A fire truck carries ladders and hoses to help put**[ out]**</sub><br>**truck** 0.3046<br><sub>A garbage truck lifts the bins and**[ empt]**</sub><br>**truck** 0.2681<br><sub>A garbage truck lifts the bins and empt**[ies]**</sub> | **truck** 0.1938<br><sub>A fire truck carries ladders and hoses to help put**[ out]**</sub><br>**truck** 0.1555<br><sub>A garbage truck lifts the bins and**[ empt]**</sub><br>**saxophone** 0.1477 ◦<br><sub>A thin wooden reed**[ vibr]**</sub> |
| L14 | **truck** 0.3385<br><sub>A garbage truck lifts the bins and**[ empt]**</sub><br>**truck** 0.3057<br><sub>A garbage truck lifts the bins and empt**[ies]**</sub><br>**truck** 0.2916<br><sub>A fire truck carries ladders and hoses to help**[ put]**</sub> | **truck** 0.1812<br><sub>A garbage truck lifts the bins and**[ empt]**</sub><br>**koala** 0.1583<br><sub>When awake, the koala**[ nib]**</sub><br>**monkey** 0.1517 ◦<br><sub>**[N]**</sub> |
| L21 | **cello** 0.4014<br><sub>Movie soundtracks often use the cello to make a scene feel calm and**[ tender]**</sub><br>**truck** 0.3873<br><sub>A garbage truck lifts the bins and**[ empt]**</sub><br>**rhino** 0.3870<br><sub>A rhino coats itself in mud to**[ protect]**</sub> | **truck** 0.1877<br><sub>A garbage truck lifts the bins and**[ empt]**</sub><br>**koala** 0.1809<br><sub>When awake, the koala**[ nib]**</sub><br>**saxophone** 0.1480 ◦<br><sub>A thin wooden reed**[ vibr]**</sub> |
| L27 | **pineapple** 0.3879<br><sub>It takes about two years for one pineapple to grow and**[ rip]**</sub><br>**saxophone** 0.3779<br><sub>A saxophone player bends notes to make them sound soft and**[ dream]**</sub><br>**rhino** 0.3759<br><sub>A rhino coats itself in mud to**[ protect]**</sub> | **pineapple** 0.1467<br><sub>It takes about two years for one pineapple to grow and**[ rip]**</sub><br>**gorilla** 0.1443<br><sub>People are amazed at how gently a big gorilla cr**[ad]**</sub><br>**harmonica** 0.1433 ◦<br><sub>A**[ harmon]**</sub> |

</details>

<details><summary><b>ize</b> <sub>token 83 · position 82 · id 553</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **ambulance** 0.3698<br><sub>Paramedics ride in the back of the ambulance to care**[ for]**</sub><br>**truck** 0.3691<br><sub>A fire truck carries ladders and hoses to help put**[ out]**</sub><br>**truck** 0.3309<br><sub>A garbage truck lifts the bins and empt**[ies]**</sub> | **truck** 0.2298<br><sub>A fire truck carries ladders and hoses to help put**[ out]**</sub><br>**ambulance** 0.1717<br><sub>Paramedics ride in the back of the ambulance to care**[ for]**</sub><br>**tambourine** 0.1668<br><sub>At street festivals, dancers carry a tambourine as they spin and tw**[irl]**</sub> |
| L14 | **truck** 0.2883<br><sub>A fire truck carries ladders and hoses to help put**[ out]**</sub><br>**helicopter** 0.2498<br><sub>Over busy highways, a news helicopter hovers to report**[ on]**</sub><br>**helicopter** 0.2484<br><sub>A rescue helicopter lowers a rope to**[ lift]**</sub> | **truck** 0.1424<br><sub>A fire truck carries ladders and hoses to help put**[ out]**</sub><br>**dominoes** 0.1309<br><sub>Standing dominoes in a long winding row lets one tap topp**[le]**</sub><br>**pineapple** 0.1282<br><sub>It takes about two years for one pineapple to grow and rip**[en]**</sub> |
| L21 | **owl** 0.3164<br><sub>An owl hoots softly from the treetops to call**[ to]**</sub><br>**trumpet** 0.2841<br><sub>Fanfares on a shiny trumpet**[ announce]**</sub><br>**eagle** 0.2839<br><sub>Diving fast, the eagle sn**[atches]**</sub> | **owl** 0.1338<br><sub>An owl hoots softly from the treetops to call**[ to]**</sub><br>**bowling** 0.1331 ◦<br><sub>Knocking down**[ all]**</sub><br>**trumpet** 0.1247<br><sub>Fanfares on a shiny trumpet**[ announce]**</sub> |
| L27 | **helicopter** 0.3739 ◦<br><sub>On the roof**[ of]**</sub><br>**motorcycle** 0.3626 ◦<br><sub>The rider**[ of]**</sub><br>**taxi** 0.3613 ◦<br><sub>The driver**[ of]**</sub> | **submarine** 0.1196 ◦<br><sub>At the naval base**[,]**</sub><br>**accordion** 0.1008<br><sub>Straps hold the heavy accordion against the chest**[ of]**</sub><br>**archery** 0.0956<br><sub>Campers cheer when a friend's archery arrow lands near**[ the]**</sub> |

</details>

<details><summary><b>␣</b> <sub>token 84 · position 83 · id 220</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **eagle** 0.3809<br><sub>Bird watchers use binoculars to follow an eagle circling over**[ the]**</sub><br>**ambulance** 0.3806<br><sub>Paramedics ride in the back of the ambulance to care for**[ the]**</sub><br>**ambulance** 0.3713 ◦<br><sub>During school visits, paramedics let kids peek inside**[ the]**</sub> | **seesaw** 0.1540<br><sub>Big brothers sometimes hold the seesaw down to tease**[ little]**</sub><br>**duck** 0.1275 ●<br><sub>A mother duck leads a line of fluffy**[ duck]**</sub><br>**koala** 0.1250<br><sub>When awake, the koala nibbles**[ e]**</sub> |
| L14 | **seesaw** 0.2626<br><sub>Big brothers sometimes hold the seesaw down to tease**[ little]**</sub><br>**cello** 0.2538<br><sub>In a string quartet, the cello sits beside**[ the]**</sub><br>**kite** 0.2535 ◦<br><sub>A long tail of ribbons trails behind**[ the]**</sub> | **seesaw** 0.1422<br><sub>Big brothers sometimes hold the seesaw down to tease**[ little]**</sub><br>**seesaw** 0.1074<br><sub>When one rider pushes up, the seesaw tips and the**[ other]**</sub><br>**koala** 0.0973<br><sub>Each young koala, called a joey, rides inside its**[ mother]**</sub> |
| L21 | **golf** 0.3667<br><sub>On a green rolling course, golf players walk from hole**[ to]**</sub><br>**motorcycle** 0.3626 ◦<br><sub>The rider**[ of]**</sub><br>**submarine** 0.3541 ◦<br><sub>A tall tower**[ called]**</sub> | **xylophone** 0.1231<br><sub>Shorter bars on a xylophone make higher notes than the**[ long]**</sub><br>**guitar** 0.1231<br><sub>Around the campfire, a guitar is passed from friend**[ to]**</sub><br>**parrot** 0.1222 ◦<br><sub>Two toes point forward and**[ two]**</sub> |
| L27 | **monkey** 0.2827<br><sub>A playful monkey leaps from branch**[ to]**</sub><br>**golf** 0.2788<br><sub>On a green rolling course, golf players walk from hole**[ to]**</sub><br>**guitar** 0.2722<br><sub>Around the campfire, a guitar is passed from friend**[ to]**</sub> | **monkey** 0.1033<br><sub>A playful monkey leaps from branch**[ to]**</sub><br>**golf** 0.0808<br><sub>On a green rolling course, golf players walk from hole**[ to]**</sub><br>**parrot** 0.0795 ◦<br><sub>Two toes point forward and**[ two]**</sub> |

</details>

<details open><summary><b>001</b> <sub>token 85 · position 84 · id 4119</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **tambourine** 0.2523 ◦<br><sub>A thin skin stretched over the**[ tamb]**</sub><br>**saxophone** 0.2513 ◦<br><sub>A thin wooden reed vibrates against the mouth**[piece]**</sub><br>**owl** 0.2495<br><sub>At night, the owl flies silently while hunting for**[ mice]**</sub> | **carrot** 0.1242<br><sub>A raw carrot crunches loudly, while a cooked**[ one]**</sub><br>**parrot** 0.0993 ◦<br><sub>Two toes point forward and two**[ point]**</sub><br>**cherry** 0.0967 ◦<br><sub>Pairs of fruit often hang together, joined by**[ one]**</sub> |
| L14 | **chess** 0.2682 ◦<br><sub>A computer first beat the world**[ champion]**</sub><br>**checkers** 0.2577 ◦<br><sub>Jumping over an**[ opponent]**</sub><br>**seesaw** 0.2447<br><sub>Big brothers sometimes hold the seesaw down to tease**[ little]**</sub> | **chess** 0.1498 ◦<br><sub>A computer first beat the world**[ champion]**</sub><br>**koala** 0.1430<br><sub>Each young koala, called a joey, rides inside its**[ mother]**</sub><br>**monkey** 0.1076<br><sub>Friends groom each other, and a monkey will pick bits from a**[ friend]**</sub> |
| L21 | **checkers** 0.2965 ◦<br><sub>Jumping over an**[ opponent]**</sub><br>**owl** 0.2922<br><sub>An owl hoots softly from the treetops to call to its**[ mate]**</sub><br>**archery** 0.2877 ◦<br><sub>Colorful rings circle the bullsey**[e]**</sub> | **cello** 0.1308<br><sub>In a string quartet, the cello sits beside the viol**[a]**</sub><br>**rhino** 0.1280<br><sub>The horn of a rhino is made of ker**[atin]**</sub><br>**gymnastics** 0.1249<br><sub>In big arenas, gymnastics teams compete on beams,**[ bars]**</sub> |
| L27 | **parrot** 0.4619<br><sub>In pirate stories, a parrot often sits on the**[ captain]**</sub><br>**violin** 0.4476<br><sub>Tucked under the chin, the violin rests on the**[ player]**</sub><br>**carrot** 0.4425 ◦<br><sub>Hundreds of years**[ ago]**</sub> | **koala** 0.1810<br><sub>Each young koala, called a jo**[ey]**</sub><br>**parrot** 0.1656<br><sub>In pirate stories, a parrot often sits on the**[ captain]**</sub><br>**gymnastics** 0.1570<br><sub>In big arenas, gymnastics teams compete on beams,**[ bars]**</sub> |

</details>

<details><summary><b>,</b> <sub>token 86 · position 85 · id 11</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **swan** 0.3884<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**panda** 0.3735<br><sub>A newborn panda is pink and tiny**[,]**</sub><br>**eagle** 0.3726<br><sub>From far up in the sky, an eagle can spot a tiny rabbit**[.]**</sub> | **swan** 0.1765<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**rocket** 0.1442<br><sub>At the launch pad, a rocket stands upright**[,]**</sub><br>**panda** 0.1417<br><sub>A newborn panda is pink and tiny**[,]**</sub> |
| L14 | **rhino** 0.2777<br><sub>The horn of a rhino is made of keratin**[,]**</sub><br>**swan** 0.2753<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**chess** 0.2697 ◦<br><sub>A computer first beat the world champion**[ at]**</sub> | **rhino** 0.2009<br><sub>The horn of a rhino is made of keratin**[,]**</sub><br>**swan** 0.1711<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**carrot** 0.1611<br><sub>Eating a carrot gives the body vitamin A**[,]**</sub> |
| L21 | **swan** 0.2854<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**checkers** 0.2819<br><sub>A computer program solved checkers completely**[,]**</sub><br>**gorilla** 0.2784 ◦<br><sub>Deep in the misty mountain forests of central Africa**[,]**</sub> | **swan** 0.1870<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**checkers** 0.1668<br><sub>A computer program solved checkers completely**[,]**</sub><br>**carrot** 0.1607<br><sub>A raw carrot crunches loudly**[,]**</sub> |
| L27 | **taxi** 0.3075 ◦<br><sub>The driver**[ of]**</sub><br>**taxi** 0.3055<br><sub>In pretend play, one child drives the taxi**[ while]**</sub><br>**checkers** 0.3035<br><sub>A computer program solved checkers completely**[,]**</sub> | **checkers** 0.1598<br><sub>A computer program solved checkers completely**[,]**</sub><br>**gorilla** 0.1201<br><sub>The gorilla**[ is]**</sub><br>**swan** 0.1187<br><sub>Snowy white feathers cover the swan**[,]**</sub> |

</details>

<details><summary><b>the</b> <sub>token 87 · position 86 · id 279</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **rhino** 0.5044<br><sub>The horn of a rhino is made of keratin,**[ the]**</sub><br>**trumpet** 0.4189 ◦<br><sub>Uncoiled,**[ the]**</sub><br>**tractor** 0.4077 ◦<br><sub>Slow but mighty,**[ the]**</sub> | **rhino** 0.3638<br><sub>The horn of a rhino is made of keratin,**[ the]**</sub><br>**trumpet** 0.2941 ◦<br><sub>Uncoiled,**[ the]**</sub><br>**swimming** 0.2588 ◦<br><sub>Goggles,**[ a]**</sub> |
| L14 | **koala** 0.3931 ◦<br><sub>Tall eucalyptus forests in eastern Australia are home to**[ the]**</sub><br>**lion** 0.3886 ◦<br><sub>Inside its large zoo enclosure,**[ the]**</sub><br>**airplane** 0.3849 ◦<br><sub>Racing down the runway,**[ the]**</sub> | **rhino** 0.2336<br><sub>The horn of a rhino is made of keratin,**[ the]**</sub><br>**elephant** 0.1678<br><sub>The elephant is**[ the]**</sub><br>**gorilla** 0.1609<br><sub>The gorilla is**[ the]**</sub> |
| L21 | **owl** 0.3999 ◦<br><sub>In many stories,**[ the]**</sub><br>**lion** 0.3999 ◦<br><sub>In many stories,**[ the]**</sub><br>**drum** 0.3964 ◦<br><sub>Long ago,**[ the]**</sub> | **gorilla** 0.1984 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub><br>**trumpet** 0.1847 ◦<br><sub>Uncoiled,**[ the]**</sub><br>**tuba** 0.1770<br><sub>Its low rumbling voice makes the tuba**[ the]**</sub> |
| L27 | **gorilla** 0.3200 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub><br>**owl** 0.3154 ◦<br><sub>In many stories,**[ the]**</sub><br>**lion** 0.3154 ◦<br><sub>In many stories,**[ the]**</sub> | **gorilla** 0.1749 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub><br>**panda** 0.1416 ◦<br><sub>High in the misty mountains of China,**[ a]**</sub><br>**tiger** 0.1321 ◦<br><sub>Even**[ the]**</sub> |

</details>

<details><summary><b>world</b> <sub>token 88 · position 87 · id 1917</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **chess** 0.5482 ◦<br><sub>A computer first beat the**[ world]**</sub><br>**ostrich** 0.4711<br><sub>The ostrich lays the biggest egg of any bird in the**[ world]**</sub><br>**soccer** 0.4228 ◦<br><sub>More people around the**[ world]**</sub> | **chess** 0.4530 ◦<br><sub>A computer first beat the**[ world]**</sub><br>**ostrich** 0.3533<br><sub>The ostrich lays the biggest egg of any bird in the**[ world]**</sub><br>**drum** 0.2857 ◦<br><sub>Around the**[ world]**</sub> |
| L14 | **chess** 0.5931 ◦<br><sub>A computer first beat the**[ world]**</sub><br>**drum** 0.4518 ◦<br><sub>Around the**[ world]**</sub><br>**ostrich** 0.4442<br><sub>The ostrich lays the biggest egg of any bird in the**[ world]**</sub> | **chess** 0.4784 ◦<br><sub>A computer first beat the**[ world]**</sub><br>**drum** 0.3443 ◦<br><sub>Around the**[ world]**</sub><br>**ostrich** 0.3343<br><sub>The ostrich lays the biggest egg of any bird in the**[ world]**</sub> |
| L21 | **chess** 0.6128 ◦<br><sub>A computer first beat the**[ world]**</sub><br>**ostrich** 0.4185<br><sub>The ostrich lays the biggest egg of any bird in the**[ world]**</sub><br>**surfing** 0.4137<br><sub>Ancient Hawaiians practiced surfing long before it spread around the**[ world]**</sub> | **chess** 0.5841 ◦<br><sub>A computer first beat the**[ world]**</sub><br>**ostrich** 0.4083<br><sub>The ostrich lays the biggest egg of any bird in the**[ world]**</sub><br>**surfing** 0.3717<br><sub>Ancient Hawaiians practiced surfing long before it spread around the**[ world]**</sub> |
| L27 | **chess** 0.5025 ◦<br><sub>A computer first beat the**[ world]**</sub><br>**parrot** 0.3878<br><sub>In pirate stories, a parrot often sits on the**[ captain]**</sub><br>**surfing** 0.3860<br><sub>Ancient Hawaiians practiced surfing long before it spread around the**[ world]**</sub> | **chess** 0.4197 ◦<br><sub>A computer first beat the**[ world]**</sub><br>**surfing** 0.2614<br><sub>Ancient Hawaiians practiced surfing long before it spread around the**[ world]**</sub><br>**ostrich** 0.2414<br><sub>The ostrich lays the biggest egg of any bird in the**[ world]**</sub> |

</details>

<details><summary><b>'s</b> <sub>token 89 · position 88 · id 596</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **ostrich** 0.4702<br><sub>The ostrich lays the biggest egg of any bird in the**[ world]**</sub><br>**chess** 0.3978 ◦<br><sub>A computer first beat the**[ world]**</sub><br>**carrot** 0.3492<br><sub>In storybooks, a rabbit happily munches a carrot from the farmer**['s]**</sub> | **ostrich** 0.3660<br><sub>The ostrich lays the biggest egg of any bird in the**[ world]**</sub><br>**chess** 0.3021 ◦<br><sub>A computer first beat the**[ world]**</sub><br>**violin** 0.2090<br><sub>Tucked under the chin, the violin rests on the player**['s]**</sub> |
| L14 | **chess** 0.3880 ◦<br><sub>A computer first beat the**[ world]**</sub><br>**ostrich** 0.3261<br><sub>The ostrich lays the biggest egg of any bird in the**[ world]**</sub><br>**soccer** 0.2941 ◦<br><sub>More people around the**[ world]**</sub> | **chess** 0.2975 ◦<br><sub>A computer first beat the**[ world]**</sub><br>**ostrich** 0.2436<br><sub>The ostrich lays the biggest egg of any bird in the**[ world]**</sub><br>**drum** 0.2134 ◦<br><sub>Around the**[ world]**</sub> |
| L21 | **robin** 0.3636<br><sub>Many people think a robin is one of**[ the]**</sub><br>**tiger** 0.3501<br><sub>A tiger is**[ the]**</sub><br>**tiger** 0.3439 ◦<br><sub>Even**[ the]**</sub> | **chess** 0.2573 ◦<br><sub>A computer first beat the**[ world]**</sub><br>**robin** 0.2483<br><sub>Many people think a robin is one of**[ the]**</sub><br>**tiger** 0.2198 ◦<br><sub>Even**[ the]**</sub> |
| L27 | **tiger** 0.3897 ◦<br><sub>Even**[ the]**</sub><br>**cello** 0.3611<br><sub>Many people say the cello sounds**[ the]**</sub><br>**flute** 0.3609 ◦<br><sub>One of**[ the]**</sub> | **robin** 0.2314<br><sub>Many people think a robin is one of**[ the]**</sub><br>**tiger** 0.2257 ◦<br><sub>Even**[ the]**</sub><br>**cello** 0.1954<br><sub>Many people say the cello sounds**[ the]**</sub> |

</details>

<details><summary><b>most</b> <sub>token 90 · position 89 · id 1455</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **badminton** 0.5355<br><sub>In Indonesia and China, badminton is one of the**[ most]**</sub><br>**cello** 0.3757<br><sub>Many people say the cello sounds the**[ most]**</sub><br>**ostrich** 0.3338<br><sub>The ostrich lays the biggest egg of any bird in the**[ world]**</sub> | **badminton** 0.4376<br><sub>In Indonesia and China, badminton is one of the**[ most]**</sub><br>**cello** 0.2823<br><sub>Many people say the cello sounds the**[ most]**</sub><br>**lion** 0.2619 ◦<br><sub>**[Most]**</sub> |
| L14 | **badminton** 0.4604<br><sub>In Indonesia and China, badminton is one of the**[ most]**</sub><br>**cello** 0.3868<br><sub>Many people say the cello sounds the**[ most]**</sub><br>**badminton** 0.3029 ◦<br><sub>Real feathers from geese are used to make the**[ best]**</sub> | **badminton** 0.3500<br><sub>In Indonesia and China, badminton is one of the**[ most]**</sub><br>**cello** 0.2746<br><sub>Many people say the cello sounds the**[ most]**</sub><br>**rhino** 0.2202 ◦<br><sub>**[Most]**</sub> |
| L21 | **badminton** 0.4688<br><sub>In Indonesia and China, badminton is one of the**[ most]**</sub><br>**basketball** 0.3561<br><sub>Many basketball players are**[ very]**</sub><br>**pumpkin** 0.3492<br><sub>Some prize pumpkin giants are**[ so]**</sub> | **badminton** 0.3675<br><sub>In Indonesia and China, badminton is one of the**[ most]**</sub><br>**lion** 0.2445 ◦<br><sub>**[Most]**</sub><br>**golf** 0.2445 ◦<br><sub>**[Most]**</sub> |
| L27 | **badminton** 0.3627<br><sub>In Indonesia and China, badminton is one of the**[ most]**</sub><br>**basketball** 0.2956<br><sub>Many basketball players are**[ very]**</sub><br>**tambourine** 0.2955 ◦<br><sub>Even**[ very]**</sub> | **badminton** 0.2427<br><sub>In Indonesia and China, badminton is one of the**[ most]**</sub><br>**rhino** 0.1605 ◦<br><sub>**[Most]**</sub><br>**golf** 0.1605 ◦<br><sub>**[Most]**</sub> |

</details>

<details><summary><b>notorious</b> <sub>token 91 · position 90 · id 44081</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **yo-yo** 0.4384 ◦<br><sub>A**[ famous]**</sub><br>**tennis** 0.4011 ◦<br><sub>One**[ famous]**</sub><br>**swan** 0.3926 ◦<br><sub>In a**[ famous]**</sub> | **yo-yo** 0.3296 ◦<br><sub>A**[ famous]**</sub><br>**swan** 0.2792 ◦<br><sub>In a**[ famous]**</sub><br>**pineapple** 0.2751 ◦<br><sub>Hawaii is**[ famous]**</sub> |
| L14 | **badminton** 0.3422<br><sub>In Indonesia and China, badminton is one of the most**[ popular]**</sub><br>**yo-yo** 0.3338 ◦<br><sub>A**[ famous]**</sub><br>**tennis** 0.3185 ◦<br><sub>One**[ famous]**</sub> | **yo-yo** 0.2478 ◦<br><sub>A**[ famous]**</sub><br>**badminton** 0.2252<br><sub>In Indonesia and China, badminton is one of the most**[ popular]**</sub><br>**swan** 0.2202 ◦<br><sub>In a**[ famous]**</sub> |
| L21 | **yo-yo** 0.3238 ◦<br><sub>A**[ famous]**</sub><br>**tennis** 0.3070 ◦<br><sub>One**[ famous]**</sub><br>**monkey** 0.3026 ◦<br><sub>In many cartoons, a cheek**[y]**</sub> | **yo-yo** 0.2150 ◦<br><sub>A**[ famous]**</sub><br>**tennis** 0.1871 ◦<br><sub>One**[ famous]**</sub><br>**volleyball** 0.1525 ◦<br><sub>A**[ powerful]**</sub> |
| L27 | **yo-yo** 0.2628 ◦<br><sub>A**[ famous]**</sub><br>**monkey** 0.2599 ◦<br><sub>In many cartoons, a cheek**[y]**</sub><br>**tennis** 0.2464 ◦<br><sub>One**[ famous]**</sub> | **yo-yo** 0.1470 ◦<br><sub>A**[ famous]**</sub><br>**tennis** 0.1203 ◦<br><sub>One**[ famous]**</sub><br>**lion** 0.1203 ◦<br><sub>In many stories,**[ the]**</sub> |

</details>

<details><summary><b>assassin</b> <sub>token 92 · position 91 · id 68769</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **archery** 0.3432 ◦<br><sub>In old legends,**[ heroes]**</sub><br>**tiger** 0.3416 ●<br><sub>Bold black stripes cross the orange fur of a**[ tiger]**</sub><br>**robot** 0.3366 ●<br><sub>Kids build a simple**[ robot]**</sub> | **basketball** 0.1618 ◦<br><sub>On city playgrounds, friends**[ shoot]**</sub><br>**guitar** 0.1455 ◦<br><sub>Many song**[writers]**</sub><br>**archery** 0.1394 ◦<br><sub>In old legends, heroes in the forest are famous for their**[ arch]**</sub> |
| L14 | **lion** 0.3479 ●<br><sub>Around the head of a male**[ lion]**</sub><br>**rocket** 0.3476<br><sub>A rocket carried the first**[ astronauts]**</sub><br>**eagle** 0.3462 ●<br><sub>Bird watchers use binoculars to follow an**[ eagle]**</sub> | **chess** 0.1592 ◦<br><sub>A computer first beat the world**[ champion]**</sub><br>**trampoline** 0.1475<br><sub>The first trampoline was inspired by the safety nets used by circus acrob**[ats]**</sub><br>**marbles** 0.1448 ◦<br><sub>Flicking a**[ shooter]**</sub> |
| L21 | **trampoline** 0.3500<br><sub>The first trampoline was inspired by the safety nets used by circus acrob**[ats]**</sub><br>**archery** 0.3210<br><sub>Olympic archery targets are placed seventy meters away from the arch**[ers]**</sub><br>**checkers** 0.3165 ◦<br><sub>Jumping over an**[ opponent]**</sub> | **trampoline** 0.1623<br><sub>The first trampoline was inspired by the safety nets used by circus acrob**[ats]**</sub><br>**penguin** 0.1382 ◦<br><sub>Like a tiny**[ waiter]**</sub><br>**tuba** 0.1367<br><sub>Its low rumbling voice makes the tuba the**[ bass]**</sub> |
| L27 | **owl** 0.3596<br><sub>An owl hoots softly from the treetops to call to its**[ mate]**</sub><br>**zebra** 0.3502<br><sub>Large herds of zebra roam across the open grasslands of eastern**[ Africa]**</sub><br>**cherry** 0.3460<br><sub>Every spring, crowds gather in parks to admire cherry blossoms in full**[ bloom]**</sub> | **koala** 0.1357<br><sub>Each young koala, called a jo**[ey]**</sub><br>**duck** 0.1222 ◦<br><sub>Each**[ autumn]**</sub><br>**chess** 0.1160<br><sub>Each chess player starts with sixteen pieces, including a**[ king]**</sub> |

</details>

<details><summary><b>,</b> <sub>token 93 · position 92 · id 11</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **eagle** 0.3459<br><sub>An eagle has broad wings, sharp talons**[,]**</sub><br>**koala** 0.3442<br><sub>Each young koala, called a joey**[,]**</sub><br>**ostrich** 0.3415<br><sub>With long powerful legs, the ostrich can run faster than any other bird**[.]**</sub> | **koala** 0.1837<br><sub>Each young koala, called a joey**[,]**</sub><br>**gorilla** 0.1541 ◦<br><sub>Deep in the misty mountain forests of central Africa**[,]**</sub><br>**chess** 0.1365 ◦<br><sub>A computer first beat the world champion**[ at]**</sub> |
| L14 | **swan** 0.2587<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**rhino** 0.2495<br><sub>Keepers gently scratch the rhino behind its ears**[,]**</sub><br>**eagle** 0.2475<br><sub>Diving fast, the eagle snatches a fish from the river**[ with]**</sub> | **swan** 0.1649<br><sub>Snowy white feathers cover the swan**[,]**</sub><br>**rhino** 0.1443<br><sub>Keepers gently scratch the rhino behind its ears**[,]**</sub><br>**shelf** 0.1390<br><sub>A floating shelf hides its supports inside the wall**[,]**</sub> |
| L21 | **checkers** 0.3108<br><sub>A computer program solved checkers completely**[,]**</sub><br>**flute** 0.2814 ◦<br><sub>A player blows across the hole, not into it**[,]**</sub><br>**rhino** 0.2810<br><sub>Keepers gently scratch the rhino behind its ears**[,]**</sub> | **checkers** 0.1985<br><sub>A computer program solved checkers completely**[,]**</sub><br>**flute** 0.1974 ◦<br><sub>A player blows across the hole, not into it**[,]**</sub><br>**shelf** 0.1834<br><sub>A floating shelf hides its supports inside the wall**[,]**</sub> |
| L27 | **checkers** 0.2982<br><sub>A computer program solved checkers completely**[,]**</sub><br>**shelf** 0.2751<br><sub>A floating shelf hides its supports inside the wall**[,]**</sub><br>**flute** 0.2645 ◦<br><sub>A player blows across the hole, not into it**[,]**</sub> | **checkers** 0.1998<br><sub>A computer program solved checkers completely**[,]**</sub><br>**volleyball** 0.1725<br><sub>A powerful volleyball spike**[ can]**</sub><br>**flute** 0.1712 ◦<br><sub>A player blows across the hole, not into it**[,]**</sub> |

</details>

<details><summary><b>in</b> <sub>token 94 · position 93 · id 304</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **cherry** 0.4247<br><sub>Every spring, crowds gather in parks to admire cherry blossoms**[ in]**</sub><br>**monkey** 0.4186<br><sub>A howler monkey can be heard calling from miles away**[ in]**</sub><br>**helicopter** 0.4037<br><sub>Maple seeds twirl to the ground like a tiny helicopter**[ in]**</sub> | **cherry** 0.1911<br><sub>Every spring, crowds gather in parks to admire cherry blossoms**[ in]**</sub><br>**dominoes** 0.1680<br><sub>Kids gasp as a whole room of falling dominoes clicks down**[ in]**</sub><br>**flute** 0.1649 ◦<br><sub>A player blows across the hole, not into it,**[ to]**</sub> |
| L14 | **owl** 0.4393<br><sub>At night, the owl flies silently while hunting for mice**[ in]**</sub><br>**hockey** 0.4263 ◦<br><sub>A goalie in thick pads blocks shots**[ in]**</sub><br>**zebra** 0.4261<br><sub>When it senses trouble, a zebra kicks hard and runs away**[ in]**</sub> | **hockey** 0.1773 ◦<br><sub>A goalie in thick pads blocks shots**[ in]**</sub><br>**owl** 0.1724<br><sub>At night, the owl flies silently while hunting for mice**[ in]**</sub><br>**baseball** 0.1724<br><sub>In summer ballparks, fans eat hot dogs while watching baseball**[ in]**</sub> |
| L21 | **volleyball** 0.3859<br><sub>Crowds cheer as the volleyball flies back and forth**[ in]**</sub><br>**trampoline** 0.3789<br><sub>Olympic athletes do flips and twists on a trampoline**[ in]**</sub><br>**helicopter** 0.3680<br><sub>A helicopter can land**[ in]**</sub> | **trampoline** 0.1543<br><sub>Olympic athletes do flips and twists on a trampoline**[ in]**</sub><br>**penguin** 0.1543 ◦<br><sub>Like a tiny waiter**[ in]**</sub><br>**saxophone** 0.1462<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub> |
| L27 | **volleyball** 0.3870<br><sub>Crowds cheer as the volleyball flies back and forth**[ in]**</sub><br>**penguin** 0.3652 ◦<br><sub>Like a tiny waiter**[ in]**</sub><br>**helicopter** 0.3611<br><sub>A helicopter can land**[ in]**</sub> | **penguin** 0.1602 ◦<br><sub>Like a tiny waiter**[ in]**</sub><br>**saxophone** 0.1548 ◦<br><sub>On late-night city streets**[,]**</sub><br>**dominoes** 0.1533<br><sub>Kids gasp as a whole room of falling dominoes clicks down**[ in]**</sub> |

</details>

<details><summary><b>a</b> <sub>token 95 · position 94 · id 264</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **volleyball** 0.6161<br><sub>Crowds cheer as the volleyball flies back and forth in**[ a]**</sub><br>**drum** 0.5924<br><sub>Wooden sticks with rounded tips beat the drum in**[ a]**</sub><br>**crayon** 0.5710<br><sub>In art class, every crayon is sorted by color in**[ a]**</sub> | **volleyball** 0.3331<br><sub>Crowds cheer as the volleyball flies back and forth in**[ a]**</sub><br>**basketball** 0.2775 ◦<br><sub>A long shot from far away scores three points in**[ a]**</sub><br>**drum** 0.2764<br><sub>Wooden sticks with rounded tips beat the drum in**[ a]**</sub> |
| L14 | **volleyball** 0.5177<br><sub>Crowds cheer as the volleyball flies back and forth in**[ a]**</sub><br>**owl** 0.4961<br><sub>Deep in the forest, an owl rests in**[ a]**</sub><br>**drum** 0.4946<br><sub>Wooden sticks with rounded tips beat the drum in**[ a]**</sub> | **volleyball** 0.2302<br><sub>Crowds cheer as the volleyball flies back and forth in**[ a]**</sub><br>**guitar** 0.2247 ◦<br><sub>In**[ a]**</sub><br>**cello** 0.2247 ◦<br><sub>In**[ a]**</sub> |
| L21 | **volleyball** 0.4720<br><sub>Crowds cheer as the volleyball flies back and forth in**[ a]**</sub><br>**penguin** 0.4605 ◦<br><sub>Like a tiny waiter in**[ a]**</sub><br>**saxophone** 0.4275 ◦<br><sub>On late-night city streets,**[ a]**</sub> | **volleyball** 0.2368<br><sub>Crowds cheer as the volleyball flies back and forth in**[ a]**</sub><br>**saxophone** 0.2174<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**harp** 0.2053 ◦<br><sub>In**[ a]**</sub> |
| L27 | **volleyball** 0.3929<br><sub>Crowds cheer as the volleyball flies back and forth in**[ a]**</sub><br>**penguin** 0.3568 ◦<br><sub>Like a tiny waiter in**[ a]**</sub><br>**harp** 0.3406 ◦<br><sub>In**[ a]**</sub> | **volleyball** 0.2397<br><sub>Crowds cheer as the volleyball flies back and forth in**[ a]**</sub><br>**harp** 0.2172 ◦<br><sub>In**[ a]**</sub><br>**cello** 0.2172 ◦<br><sub>In**[ a]**</sub> |

</details>

<details><summary><b>dim</b> <sub>token 96 · position 95 · id 5213</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **golf** 0.4943 ◦<br><sub>Tiny round**[ dim]**</sub><br>**submarine** 0.4918<br><sub>Deep below the ocean waves, a submarine travels quietly through the**[ dark]**</sub><br>**piano** 0.4185<br><sub>On a concert stage, the shiny black piano waits under**[ bright]**</sub> | **golf** 0.3538 ◦<br><sub>Tiny round**[ dim]**</sub><br>**submarine** 0.2985<br><sub>Deep below the ocean waves, a submarine travels quietly through the**[ dark]**</sub><br>**lamp** 0.2339<br><sub>Long before electricity, an oil lamp burned with a small flick**[ering]**</sub> |
| L14 | **submarine** 0.4665<br><sub>Deep below the ocean waves, a submarine travels quietly through the**[ dark]**</sub><br>**gorilla** 0.4401 ◦<br><sub>Deep in the**[ mist]**</sub><br>**panda** 0.4331 ◦<br><sub>High in the**[ mist]**</sub> | **submarine** 0.2906<br><sub>Deep below the ocean waves, a submarine travels quietly through the**[ dark]**</sub><br>**gorilla** 0.2578 ◦<br><sub>Deep in the**[ mist]**</sub><br>**golf** 0.2553 ◦<br><sub>Tiny round**[ dim]**</sub> |
| L21 | **golf** 0.5406 ◦<br><sub>Tiny round**[ dim]**</sub><br>**submarine** 0.4034<br><sub>Deep below the ocean waves, a submarine travels quietly through the**[ dark]**</sub><br>**piano** 0.3143<br><sub>On a concert stage, the shiny black piano waits under**[ bright]**</sub> | **golf** 0.5165 ◦<br><sub>Tiny round**[ dim]**</sub><br>**submarine** 0.2858<br><sub>Deep below the ocean waves, a submarine travels quietly through the**[ dark]**</sub><br>**lamp** 0.2050 ◦<br><sub>Children who fear the**[ dark]**</sub> |
| L27 | **golf** 0.4729 ◦<br><sub>Tiny round**[ dim]**</sub><br>**submarine** 0.3423<br><sub>Deep below the ocean waves, a submarine travels quietly through the**[ dark]**</sub><br>**potato** 0.3252 ◦<br><sub>Under the**[ thin]**</sub> | **golf** 0.4178 ◦<br><sub>Tiny round**[ dim]**</sub><br>**submarine** 0.1907<br><sub>Deep below the ocean waves, a submarine travels quietly through the**[ dark]**</sub><br>**saxophone** 0.1836<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub> |

</details>

<details><summary><b>ly</b> <sub>token 97 · position 96 · id 398</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **gorilla** 0.3967 ◦<br><sub>Deep in the mist**[y]**</sub><br>**submarine** 0.3845<br><sub>Deep below the ocean waves, a submarine travels quietly through the**[ dark]**</sub><br>**panda** 0.3752 ◦<br><sub>High in the mist**[y]**</sub> | **submarine** 0.2217<br><sub>Deep below the ocean waves, a submarine travels quietly through the**[ dark]**</sub><br>**golf** 0.2104 ◦<br><sub>Tiny round**[ dim]**</sub><br>**lamp** 0.1884<br><sub>Long before electricity, an oil lamp burned with a small flick**[ering]**</sub> |
| L14 | **gorilla** 0.4509 ◦<br><sub>Deep in the mist**[y]**</sub><br>**panda** 0.4433 ◦<br><sub>High in the mist**[y]**</sub><br>**submarine** 0.3988<br><sub>Deep below the ocean waves, a submarine travels quietly through the**[ dark]**</sub> | **submarine** 0.2053<br><sub>Deep below the ocean waves, a submarine travels quietly through the**[ dark]**</sub><br>**gorilla** 0.1885 ◦<br><sub>Deep in the mist**[y]**</sub><br>**gorilla** 0.1838 ◦<br><sub>Deep in the**[ mist]**</sub> |
| L21 | **submarine** 0.3435<br><sub>Deep below the ocean waves, a submarine travels quietly through the**[ dark]**</sub><br>**golf** 0.3091 ◦<br><sub>Tiny round**[ dim]**</sub><br>**gorilla** 0.3079 ◦<br><sub>Deep in the mist**[y]**</sub> | **golf** 0.2098 ◦<br><sub>Tiny round**[ dim]**</sub><br>**pinwheel** 0.2036<br><sub>In flower gardens, a pinwheel spins**[ brightly]**</sub><br>**gorilla** 0.1939 ◦<br><sub>People are amazed at how**[ gently]**</sub> |
| L27 | **lamp** 0.3215<br><sub>The glass shade on the lamp glows a warm yellow**[ when]**</sub><br>**harp** 0.3159 ◦<br><sub>In a grand concert**[ hall]**</sub><br>**boat** 0.2973<br><sub>On a calm lake, a fishing boat drifts slowly in the**[ early]**</sub> | **lemon** 0.1918<br><sub>A lemon can make enough electricity**[ to]**</sub><br>**harp** 0.1765 ◦<br><sub>In a grand concert**[ hall]**</sub><br>**lamp** 0.1717<br><sub>The glass shade on the lamp glows a warm yellow**[ when]**</sub> |

</details>

<details><summary><b>lit</b> <sub>token 98 · position 97 · id 13318</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **submarine** 0.4607<br><sub>Deep below the ocean waves, a submarine travels quietly through the**[ dark]**</sub><br>**piano** 0.4441<br><sub>On a concert stage, the shiny black piano waits under bright**[ lights]**</sub><br>**gorilla** 0.4145 ◦<br><sub>Deep in the mist**[y]**</sub> | **submarine** 0.2749<br><sub>Deep below the ocean waves, a submarine travels quietly through the**[ dark]**</sub><br>**piano** 0.2442<br><sub>On a concert stage, the shiny black piano waits under bright**[ lights]**</sub><br>**lamp** 0.2250<br><sub>Next to the window, a tall floor lamp**[ lights]**</sub> |
| L14 | **submarine** 0.4439<br><sub>Deep below the ocean waves, a submarine travels quietly through the**[ dark]**</sub><br>**gorilla** 0.4264 ◦<br><sub>Deep in the mist**[y]**</sub><br>**panda** 0.3959 ◦<br><sub>High in the mist**[y]**</sub> | **submarine** 0.2223<br><sub>Deep below the ocean waves, a submarine travels quietly through the**[ dark]**</sub><br>**saxophone** 0.1844 ◦<br><sub>On late**[-night]**</sub><br>**bowling** 0.1764<br><sub>Friends celebrate birthdays at bowling parties with music and flashing**[ lights]**</sub> |
| L21 | **penguin** 0.4094 ◦<br><sub>Like a tiny waiter in**[ a]**</sub><br>**saxophone** 0.4076<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**karate** 0.3797 ◦<br><sub>In a**[ quiet]**</sub> | **saxophone** 0.3094<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**saxophone** 0.2690<br><sub>On late-night city streets, a saxophone solo drifts**[ from]**</sub><br>**penguin** 0.2494 ◦<br><sub>Like a tiny waiter in**[ a]**</sub> |
| L27 | **karate** 0.3405 ◦<br><sub>In a**[ quiet]**</sub><br>**saxophone** 0.3232<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**doll** 0.3186 ◦<br><sub>In a**[ cozy]**</sub> | **saxophone** 0.2553<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**penguin** 0.2520 ◦<br><sub>Like a tiny waiter in**[ a]**</sub><br>**saxophone** 0.2193<br><sub>On late-night city streets, a saxophone solo drifts**[ from]**</sub> |

</details>

<details><summary><b>Paris</b> <sub>token 99 · position 98 · id 12366</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **accordion** 0.6436 ◦<br><sub>At festivals in**[ France]**</sub><br>**taxi** 0.5956 ◦<br><sub>In**[ London]**</sub><br>**tennis** 0.5896<br><sub>One famous tennis tournament in**[ London]**</sub> | **accordion** 0.4537 ◦<br><sub>At festivals in**[ France]**</sub><br>**taxi** 0.4184 ◦<br><sub>In**[ London]**</sub><br>**potato** 0.3772 ◦<br><sub>**[French]**</sub> |
| L14 | **accordion** 0.5057 ◦<br><sub>At festivals in**[ France]**</sub><br>**grape** 0.4957 ◦<br><sub>On sunny hillsides in**[ Italy]**</sub><br>**taxi** 0.4955 ◦<br><sub>In**[ London]**</sub> | **taxi** 0.3008 ◦<br><sub>In**[ London]**</sub><br>**accordion** 0.2604 ◦<br><sub>At festivals in**[ France]**</sub><br>**tennis** 0.2434<br><sub>One famous tennis tournament in**[ London]**</sub> |
| L21 | **violin** 0.3415 ◦<br><sub>On a busy**[ city]**</sub><br>**saxophone** 0.3405<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**taxi** 0.3211 ◦<br><sub>In**[ London]**</sub> | **taxi** 0.2783 ◦<br><sub>In**[ London]**</sub><br>**saxophone** 0.2725<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**saxophone** 0.2473<br><sub>On late-night city streets, a saxophone solo drifts**[ from]**</sub> |
| L27 | **violin** 0.3250 ◦<br><sub>On a busy**[ city]**</sub><br>**saxophone** 0.3124<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**saxophone** 0.3008<br><sub>On late-night city streets, a saxophone solo drifts from an**[ open]**</sub> | **saxophone** 0.2314<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**saxophone** 0.2157<br><sub>On late-night city streets, a saxophone solo drifts**[ from]**</sub><br>**saxophone** 0.1976<br><sub>On late-night city streets, a saxophone solo drifts from an**[ open]**</sub> |

</details>

<details><summary><b>ian</b> <sub>token 100 · position 99 · id 1122</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **accordion** 0.4897 ◦<br><sub>At festivals in**[ France]**</sub><br>**tennis** 0.4765<br><sub>One famous tennis tournament in**[ London]**</sub><br>**taxi** 0.4742 ◦<br><sub>In**[ London]**</sub> | **potato** 0.3079 ◦<br><sub>**[French]**</sub><br>**taxi** 0.3058 ◦<br><sub>In**[ London]**</sub><br>**accordion** 0.2861 ◦<br><sub>At festivals in**[ France]**</sub> |
| L14 | **gorilla** 0.4224 ◦<br><sub>Deep in the mist**[y]**</sub><br>**kangaroo** 0.4212 ◦<br><sub>Out in the dry**[ Australian]**</sub><br>**violin** 0.4189 ◦<br><sub>On a busy**[ city]**</sub> | **violin** 0.1826 ◦<br><sub>On a busy**[ city]**</sub><br>**gorilla** 0.1762 ◦<br><sub>Deep in the mist**[y]**</sub><br>**tennis** 0.1714<br><sub>One famous tennis tournament in**[ London]**</sub> |
| L21 | **saxophone** 0.4180<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**penguin** 0.3811 ◦<br><sub>Like a tiny waiter in**[ a]**</sub><br>**saxophone** 0.3776<br><sub>On late-night city streets, a saxophone solo drifts**[ from]**</sub> | **saxophone** 0.3244<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**saxophone** 0.2947<br><sub>On late-night city streets, a saxophone solo drifts**[ from]**</sub><br>**van** 0.2563 ◦<br><sub>The sliding door of**[ the]**</sub> |
| L27 | **saxophone** 0.3497<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**saxophone** 0.3363<br><sub>On late-night city streets, a saxophone solo drifts from an**[ open]**</sub><br>**saxophone** 0.3143<br><sub>On late-night city streets, a saxophone solo drifts**[ from]**</sub> | **saxophone** 0.2786<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**saxophone** 0.2466<br><sub>On late-night city streets, a saxophone solo drifts**[ from]**</sub><br>**penguin** 0.2331 ◦<br><sub>Like a tiny waiter in**[ a]**</sub> |

</details>

<details><summary><b>alley</b> <sub>token 101 · position 100 · id 54050</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **saxophone** 0.5213 ◦<br><sub>On late-night city**[ streets]**</sub><br>**violin** 0.4711 ◦<br><sub>On a busy city**[ sidewalk]**</sub><br>**van** 0.4637 ◦<br><sub>On narrow neighborhood**[ streets]**</sub> | **saxophone** 0.3187 ◦<br><sub>On late-night city**[ streets]**</sub><br>**accordion** 0.2492 ◦<br><sub>**[Street]**</sub><br>**van** 0.2214 ◦<br><sub>On narrow neighborhood**[ streets]**</sub> |
| L14 | **violin** 0.4671 ◦<br><sub>On a busy city**[ sidewalk]**</sub><br>**saxophone** 0.4594 ◦<br><sub>On late-night city**[ streets]**</sub><br>**taxi** 0.4434 ◦<br><sub>On busy downtown**[ streets]**</sub> | **saxophone** 0.2377 ◦<br><sub>On late-night city**[ streets]**</sub><br>**taxi** 0.2193 ◦<br><sub>On busy downtown**[ streets]**</sub><br>**violin** 0.2124 ◦<br><sub>On a busy city**[ sidewalk]**</sub> |
| L21 | **saxophone** 0.3910 ◦<br><sub>On late-night city**[ streets]**</sub><br>**peach** 0.3717<br><sub>At the summer market, every ripe peach smells sweet from across the**[ aisle]**</sub><br>**bowling** 0.3681<br><sub>At the bowling**[ alley]**</sub> | **saxophone** 0.2881 ◦<br><sub>On late-night city**[ streets]**</sub><br>**saxophone** 0.2301 ◦<br><sub>On late-night city streets**[,]**</sub><br>**taxi** 0.2269 ◦<br><sub>On busy downtown**[ streets]**</sub> |
| L27 | **saxophone** 0.3911 ◦<br><sub>On late-night city**[ streets]**</sub><br>**karate** 0.3893 ◦<br><sub>In a quiet practice**[ hall]**</sub><br>**harp** 0.3824 ◦<br><sub>In a grand concert**[ hall]**</sub> | **saxophone** 0.2065 ◦<br><sub>On late-night city**[ streets]**</sub><br>**karate** 0.1991 ◦<br><sub>In a quiet practice**[ hall]**</sub><br>**robot** 0.1713<br><sub>Some robot helpers in hospitals carry medicine down long**[ hall]**</sub> |

</details>

<details><summary><b>way</b> <sub>token 102 · position 101 · id 3195</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **saxophone** 0.4772 ◦<br><sub>On late-night city**[ streets]**</sub><br>**violin** 0.4387 ◦<br><sub>On a busy city**[ sidewalk]**</sub><br>**van** 0.4191 ◦<br><sub>In the school parking**[ lot]**</sub> | **saxophone** 0.2692 ◦<br><sub>On late-night city**[ streets]**</sub><br>**saxophone** 0.1974 ◦<br><sub>On late-night city streets**[,]**</sub><br>**violin** 0.1840 ◦<br><sub>On a busy city**[ sidewalk]**</sub> |
| L14 | **robot** 0.3542<br><sub>Some robot helpers in hospitals carry medicine down long hall**[ways]**</sub><br>**owl** 0.3416<br><sub>An owl hoots softly from the treet**[ops]**</sub><br>**saxophone** 0.3292 ◦<br><sub>On late-night city**[ streets]**</sub> | **robot** 0.1454<br><sub>Some robot helpers in hospitals carry medicine down long hall**[ways]**</sub><br>**saxophone** 0.1438 ●<br><sub>On late-night city streets, a sax**[ophone]**</sub><br>**airplane** 0.1308<br><sub>The first airplane flight lasted only twelve seconds over a sandy**[ beach]**</sub> |
| L21 | **saxophone** 0.3981 ◦<br><sub>On late-night city**[ streets]**</sub><br>**karate** 0.3823 ◦<br><sub>In a quiet practice**[ hall]**</sub><br>**owl** 0.3820<br><sub>An owl hoots softly from the treet**[ops]**</sub> | **saxophone** 0.1910 ◦<br><sub>On late-night city**[ streets]**</sub><br>**saxophone** 0.1727 ◦<br><sub>On late-night city streets**[,]**</sub><br>**owl** 0.1622<br><sub>Deep in the forest, an owl rests in a hollow tree**[ during]**</sub> |
| L27 | **karate** 0.4068 ◦<br><sub>In a quiet practice**[ hall]**</sub><br>**harp** 0.4045 ◦<br><sub>In a grand concert**[ hall]**</sub><br>**badminton** 0.3945<br><sub>In backyards everywhere, families string up a badminton net on summer**[ evenings]**</sub> | **karate** 0.1858 ◦<br><sub>In a quiet practice**[ hall]**</sub><br>**harp** 0.1649 ◦<br><sub>In a grand concert**[ hall]**</sub><br>**saxophone** 0.1532 ◦<br><sub>On late-night city streets**[,]**</sub> |

</details>

<details><summary><b>.</b> <sub>token 103 · position 102 · id 13</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **flamingo** 0.4750<br><sub>Large flocks of flamingo birds gather around warm, salty lakes and lagoons**[.]**</sub><br>**koala** 0.4662<br><sub>Sharp curved claws help the koala grip tree trunks as it climbs**[.]**</sub><br>**carrot** 0.4584<br><sub>Thin roots like tiny whiskers grow along each carrot as it ripens**[.]**</sub> | **flamingo** 0.1628<br><sub>Large flocks of flamingo birds gather around warm, salty lakes and lagoons**[.]**</sub><br>**badminton** 0.1488<br><sub>Cousins laugh while chasing the badminton birdie across the lawn at picnics**[.]**</sub><br>**carrot** 0.1425<br><sub>Thin roots like tiny whiskers grow along each carrot as it ripens**[.]**</sub> |
| L14 | **owl** 0.3435<br><sub>At night, the owl flies silently while hunting for mice in the fields**[.]**</sub><br>**eagle** 0.3333<br><sub>Bird watchers use binoculars to follow an eagle circling over the valley**[.]**</sub><br>**tambourine** 0.3313<br><sub>Shaking the tambourine makes the little cymbals jingle all at once**[.]**</sub> | **robot** 0.1281<br><sub>A playwright first used the word robot in a story about machine workers**[.]**</sub><br>**owl** 0.1234<br><sub>At night, the owl flies silently while hunting for mice in the fields**[.]**</sub><br>**skating** 0.1226<br><sub>Friends hold hands and laugh when they tumble during skating at the park**[.]**</sub> |
| L21 | **eagle** 0.4511<br><sub>Bird watchers use binoculars to follow an eagle circling over the valley**[.]**</sub><br>**owl** 0.4484<br><sub>At night, the owl flies silently while hunting for mice in the fields**[.]**</sub><br>**van** 0.4429<br><sub>Movers pack a big van with couches and boxes for a new home**[.]**</sub> | **van** 0.1587<br><sub>Movers pack a big van with couches and boxes for a new home**[.]**</sub><br>**seesaw** 0.1483<br><sub>Kids sing a rhyme as they bounce up and down on the seesaw together**[.]**</sub><br>**helicopter** 0.1378<br><sub>A rescue helicopter lowers a rope to lift people out of danger**[.]**</sub> |
| L27 | **monkey** 0.3565<br><sub>A howler monkey can be heard calling from miles away in the forest**[.]**</sub><br>**owl** 0.3560<br><sub>An owl hoots softly from the treetops to call to its mate**[.]**</sub><br>**penguin** 0.3476<br><sub>A hungry penguin dives deep into the sea to catch small fish**[.]**</sub> | **hippo** 0.1109<br><sub>Kids clap when the hippo yawns and shows its big teeth to the crowd**[.]**</sub><br>**guitar** 0.1067<br><sub>Kids strum a pretend guitar made from a shoebox and rubber bands**[.]**</sub><br>**seesaw** 0.1010<br><sub>Kids sing a rhyme as they bounce up and down on the seesaw together**[.]**</sub> |

</details>


Back to [`RECREATION.md`](RECREATION.md).
