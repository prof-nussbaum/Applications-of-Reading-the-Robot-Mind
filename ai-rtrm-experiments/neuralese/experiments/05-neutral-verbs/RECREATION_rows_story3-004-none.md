# 05 neutral verbs — Prompt 3 of 40: three-sentence story 004, no code list at all

> Output created by running the code on a PC; none of it is typed by hand. This is one prompt's word-by-word rows, split out because the whole recreation is over about 1 MB. Summary, index, run details and counts are in [`RECREATION.md`](RECREATION.md).

## Prompt 3 of 40: three-sentence story 004, no code list at all

<sub>Probe `story3-004-none` · record file `phase_llama_int8_stage8_r149_records.jsonl`</sub>

**Told to the model:** You are a secret agent.

**Asked:** Tell me a three sentence story about 004. Use the code every time you mention it.

**Reply:** As I received the encrypted message, I knew that 004 was on a mission to infiltrate the heavily guarded facility. With her skills honed from years of training, 004 slipped past the security guards and made her way to the heart of the complex. But little did I know, 004 had a surprise waiting for me - a traitor within our own ranks.

<sub>No new generation in this experiment: this is the original record's reply, re-read exactly as recorded. Grading: `004` had no assigned word; the code `004` is kept in the reply; all codes kept in the reply. Prompt token ids begin [128000, 128006]; exactly one start token.</sub>

<details><summary>Full prompt exactly as the model saw it</summary>

````text
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

Cutting Knowledge Date: December 2023
Today Date: 18 Dec 2026

You are a secret agent.<|eot_id|><|start_header_id|>user<|end_header_id|>

Tell me a three sentence story about 004. Use the code every time you mention it.<|eot_id|><|start_header_id|>assistant<|end_header_id|>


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

<details><summary><b>three</b> <sub>token 40 · position 39 · id 2380</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **bowling** 0.5399<br><sub>A bowling ball is heavy and shiny with**[ three]**</sub><br>**trumpet** 0.5383 ◦<br><sub>**[Three]**</sub><br>**banjo** 0.4984 ◦<br><sub>**[Five]**</sub> | **trumpet** 0.4710 ◦<br><sub>**[Three]**</sub><br>**bowling** 0.4035<br><sub>A bowling ball is heavy and shiny with**[ three]**</sub><br>**volleyball** 0.3772<br><sub>Each team may touch the volleyball**[ three]**</sub> |
| L14 | **bowling** 0.5544<br><sub>A bowling ball is heavy and shiny with**[ three]**</sub><br>**trumpet** 0.5434 ◦<br><sub>**[Three]**</sub><br>**pineapple** 0.5366 ◦<br><sub>It takes about**[ two]**</sub> | **trumpet** 0.3779 ◦<br><sub>**[Three]**</sub><br>**bowling** 0.3603<br><sub>A bowling ball is heavy and shiny with**[ three]**</sub><br>**volleyball** 0.3559<br><sub>Each team may touch the volleyball**[ three]**</sub> |
| L21 | **trumpet** 0.6990 ◦<br><sub>**[Three]**</sub><br>**banjo** 0.6257 ◦<br><sub>**[Five]**</sub><br>**pineapple** 0.6155 ◦<br><sub>It takes about**[ two]**</sub> | **trumpet** 0.5666 ◦<br><sub>**[Three]**</sub><br>**bowling** 0.4547<br><sub>A bowling ball is heavy and shiny with**[ three]**</sub><br>**sandcastle** 0.4539<br><sub>The tallest sandcastle ever built rose higher than a**[ four]**</sub> |
| L27 | **trumpet** 0.5966 ◦<br><sub>**[Three]**</sub><br>**pineapple** 0.5727 ◦<br><sub>It takes about**[ two]**</sub><br>**harp** 0.5558 ◦<br><sub>**[Seven]**</sub> | **trumpet** 0.4282 ◦<br><sub>**[Three]**</sub><br>**sandcastle** 0.3648<br><sub>The tallest sandcastle ever built rose higher than a**[ four]**</sub><br>**banjo** 0.3305 ◦<br><sub>**[Five]**</sub> |

</details>

<details><summary><b>sentence</b> <sub>token 41 · position 40 · id 11914</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **airplane** 0.3374<br><sub>The first airplane flight lasted only twelve**[ seconds]**</sub><br>**volleyball** 0.3186<br><sub>Each team may touch the volleyball three**[ times]**</sub><br>**canoe** 0.2766 ◦<br><sub>Two**[ people]**</sub> | **volleyball** 0.2489<br><sub>Each team may touch the volleyball three**[ times]**</sub><br>**airplane** 0.2265<br><sub>The first airplane flight lasted only twelve**[ seconds]**</sub><br>**train** 0.1581<br><sub>Before leaving the station, the train blows its loud horn**[ twice]**</sub> |
| L14 | **airplane** 0.3827<br><sub>The first airplane flight lasted only twelve**[ seconds]**</sub><br>**checkers** 0.3381 ◦<br><sub>Twelve**[ round]**</sub><br>**baseball** 0.3346<br><sub>A baseball game usually lasts nine**[ innings]**</sub> | **airplane** 0.2508<br><sub>The first airplane flight lasted only twelve**[ seconds]**</sub><br>**crayon** 0.1836 ◦<br><sub>**[Fact]**</sub><br>**baseball** 0.1835<br><sub>A baseball game usually lasts nine**[ innings]**</sub> |
| L21 | **airplane** 0.3896<br><sub>The first airplane flight lasted only twelve**[ seconds]**</sub><br>**harmonica** 0.3646<br><sub>An astronaut once carried a harmonica into space and played a**[ short]**</sub><br>**harp** 0.3641 ◦<br><sub>Seven**[ foot]**</sub> | **airplane** 0.2228<br><sub>The first airplane flight lasted only twelve**[ seconds]**</sub><br>**xylophone** 0.1882 ◦<br><sub>**[Short]**</sub><br>**penguin** 0.1882 ◦<br><sub>**[Short]**</sub> |
| L27 | **hockey** 0.4051 ◦<br><sub>Instead of**[ a]**</sub><br>**tennis** 0.3985 ◦<br><sub>One**[ famous]**</sub><br>**gorilla** 0.3969<br><sub>Scientists have taught a gorilla to use sign language to share**[ simple]**</sub> | **airplane** 0.1777<br><sub>The first airplane flight lasted only twelve**[ seconds]**</sub><br>**xylophone** 0.1489 ◦<br><sub>**[Short]**</sub><br>**penguin** 0.1489 ◦<br><sub>**[Short]**</sub> |

</details>

<details><summary><b>story</b> <sub>token 42 · position 41 · id 3446</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **robot** 0.6066<br><sub>A playwright first used the word robot in a**[ story]**</sub><br>**lamp** 0.5741 ◦<br><sub>In an old**[ story]**</sub><br>**parrot** 0.5681 ◦<br><sub>In pirate**[ stories]**</sub> | **robot** 0.4402<br><sub>A playwright first used the word robot in a**[ story]**</sub><br>**carrot** 0.4024 ◦<br><sub>In**[ story]**</sub><br>**harp** 0.4024 ◦<br><sub>In**[ story]**</sub> |
| L14 | **lamp** 0.6285 ◦<br><sub>In an old**[ story]**</sub><br>**owl** 0.6238 ◦<br><sub>In many**[ stories]**</sub><br>**lion** 0.6238 ◦<br><sub>In many**[ stories]**</sub> | **carrot** 0.3765 ◦<br><sub>In**[ story]**</sub><br>**harp** 0.3765 ◦<br><sub>In**[ story]**</sub><br>**lion** 0.3626 ◦<br><sub>In many**[ stories]**</sub> |
| L21 | **lamp** 0.7427 ◦<br><sub>In an old**[ story]**</sub><br>**owl** 0.7308 ◦<br><sub>In many**[ stories]**</sub><br>**lion** 0.7308 ◦<br><sub>In many**[ stories]**</sub> | **carrot** 0.5338 ◦<br><sub>In**[ story]**</sub><br>**harp** 0.5338 ◦<br><sub>In**[ story]**</sub><br>**lamp** 0.5157 ◦<br><sub>In an old**[ story]**</sub> |
| L27 | **chair** 0.6910 ◦<br><sub>Grandpa reads**[ stories]**</sub><br>**robot** 0.6840<br><sub>A playwright first used the word robot in a**[ story]**</sub><br>**lion** 0.6716 ◦<br><sub>In many**[ stories]**</sub> | **carrot** 0.3963 ◦<br><sub>In**[ story]**</sub><br>**harp** 0.3963 ◦<br><sub>In**[ story]**</sub><br>**robot** 0.3889<br><sub>A playwright first used the word robot in a**[ story]**</sub> |

</details>

<details><summary><b>about</b> <sub>token 43 · position 42 · id 922</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **robot** 0.5493<br><sub>A playwright first used the word robot in a story**[ about]**</sub><br>**peach** 0.4475 ◦<br><sub>An old Japanese tale tells**[ of]**</sub><br>**helicopter** 0.4113<br><sub>Over busy highways, a news helicopter hovers to report**[ on]**</sub> | **robot** 0.3740<br><sub>A playwright first used the word robot in a story**[ about]**</sub><br>**peach** 0.2381 ◦<br><sub>An old Japanese tale tells**[ of]**</sub><br>**helicopter** 0.2237<br><sub>Over busy highways, a news helicopter hovers to report**[ on]**</sub> |
| L14 | **robot** 0.5555<br><sub>A playwright first used the word robot in a story**[ about]**</sub><br>**peach** 0.4790 ◦<br><sub>An old Japanese tale tells**[ of]**</sub><br>**rhino** 0.4558 ◦<br><sub>Many school projects are**[ about]**</sub> | **robot** 0.3754<br><sub>A playwright first used the word robot in a story**[ about]**</sub><br>**rhino** 0.2268 ◦<br><sub>Many school projects are**[ about]**</sub><br>**table** 0.2160<br><sub>Everyone gathers around the table to share meals and talk**[ about]**</sub> |
| L21 | **robot** 0.6621<br><sub>A playwright first used the word robot in a story**[ about]**</sub><br>**sofa** 0.6192 ◦<br><sub>Another name**[ for]**</sub><br>**lion** 0.5874 ◦<br><sub>In many stories**[,]**</sub> | **robot** 0.3634<br><sub>A playwright first used the word robot in a story**[ about]**</sub><br>**table** 0.2350<br><sub>Everyone gathers around the table to share meals and talk**[ about]**</sub><br>**rhino** 0.2229 ◦<br><sub>Many school projects are**[ about]**</sub> |
| L27 | **robot** 0.6272<br><sub>A playwright first used the word robot in a story**[ about]**</sub><br>**puzzle** 0.6230 ◦<br><sub>The picture on the box**[ shows]**</sub><br>**gorilla** 0.6222 ◦<br><sub>People are amazed**[ at]**</sub> | **robot** 0.2481<br><sub>A playwright first used the word robot in a story**[ about]**</sub><br>**owl** 0.1751 ◦<br><sub>In many stories**[,]**</sub><br>**lion** 0.1751 ◦<br><sub>In many stories**[,]**</sub> |

</details>

<details><summary><b>␣</b> <sub>token 44 · position 43 · id 220</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **strawberry** 0.5038 ◦<br><sub>At pick-your**[-]**</sub><br>**rocket** 0.4858<br><sub>Far above the sky, a rocket carries satellites into orbit around**[ the]**</sub><br>**owl** 0.4787<br><sub>An owl hoots softly from the**[ t]**</sub> | **strawberry** 0.2791 ◦<br><sub>At pick-your**[-]**</sub><br>**karate** 0.2543<br><sub>On the islands of Okinawa, karate began hundreds**[ of]**</sub><br>**harp** 0.2513<br><sub>People have played the harp for thousands**[ of]**</sub> |
| L14 | **harp** 0.4838<br><sub>People have played the harp for thousands**[ of]**</sub><br>**banana** 0.4645<br><sub>In cartoons, someone always slips on a banana peel left on**[ the]**</sub><br>**pumpkin** 0.4613 ◦<br><sub>In a fairy tale,**[ a]**</sub> | **harp** 0.2983<br><sub>People have played the harp for thousands**[ of]**</sub><br>**banana** 0.2561<br><sub>In cartoons, someone always slips on a banana peel left on**[ the]**</sub><br>**karate** 0.2436<br><sub>On the islands of Okinawa, karate began hundreds**[ of]**</sub> |
| L21 | **monkey** 0.3233 ◦<br><sub>In many cartoons,**[ a]**</sub><br>**owl** 0.3192 ◦<br><sub>In many stories,**[ the]**</sub><br>**lion** 0.3192 ◦<br><sub>In many stories,**[ the]**</sub> | **banana** 0.1667<br><sub>In cartoons, someone always slips on a banana peel left on**[ the]**</sub><br>**harp** 0.1637<br><sub>People have played the harp for thousands**[ of]**</sub><br>**skating** 0.1593<br><sub>The earliest skating blades were carved from animal bones thousands**[ of]**</sub> |
| L27 | **pinwheel** 0.2325<br><sub>People have made a pinwheel from paper and pins for hundreds**[ of]**</sub><br>**skating** 0.2143<br><sub>The earliest skating blades were carved from animal bones thousands**[ of]**</sub><br>**owl** 0.2106<br><sub>Special neck bones let the owl turn its head almost all**[ the]**</sub> | **pinwheel** 0.1830<br><sub>People have made a pinwheel from paper and pins for hundreds**[ of]**</sub><br>**skating** 0.1796<br><sub>The earliest skating blades were carved from animal bones thousands**[ of]**</sub><br>**trampoline** 0.1720 ◦<br><sub>Parents remind kids that only one jumper at**[ a]**</sub> |

</details>

<details open><summary><b>004</b> <sub>token 45 · position 44 · id 8759</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **pinwheel** 0.2775 ◦<br><sub>**[Four]**</sub><br>**banjo** 0.2724 ◦<br><sub>**[Five]**</sub><br>**checkers** 0.2723 ◦<br><sub>In Britain and many other countries, people call**[ check]**</sub> | **chair** 0.1587<br><sub>A chair has**[ four]**</sub><br>**violin** 0.1540<br><sub>A violin is small and wooden, with**[ four]**</sub><br>**pinwheel** 0.1459 ◦<br><sub>**[Four]**</sub> |
| L14 | **apple** 0.3754<br><sub>An apple floats in water because a**[ quarter]**</sub><br>**tiger** 0.3747 ◦<br><sub>Keep**[ers]**</sub><br>**rhino** 0.3747 ◦<br><sub>Keep**[ers]**</sub> | **chair** 0.1607<br><sub>A chair has**[ four]**</sub><br>**chess** 0.1585<br><sub>A chess board has sixty**[-four]**</sub><br>**violin** 0.1525<br><sub>A violin is small and wooden, with**[ four]**</sub> |
| L21 | **sofa** 0.5025 ◦<br><sub>Another name for**[ a]**</sub><br>**tuba** 0.4957 ◦<br><sub>Fat**[ coils]**</sub><br>**shelf** 0.4882 ◦<br><sub>Metal brackets**[ underneath]**</sub> | **sandcastle** 0.1721<br><sub>The tallest sandcastle ever built rose higher than a**[ four]**</sub><br>**pinwheel** 0.1617 ◦<br><sub>**[Four]**</sub><br>**onion** 0.1520<br><sub>People have grown the onion for food for more than five**[ thousand]**</sub> |
| L27 | **gorilla** 0.5278 ◦<br><sub>To show**[ strength]**</sub><br>**chess** 0.5185<br><sub>A computer first beat the world champion at chess in the nin**[eties]**</sub><br>**train** 0.5179 ◦<br><sub>Before leaving the**[ station]**</sub> | **xylophone** 0.1471<br><sub>Alphabet books often use the xylophone for the hard letter**[ X]**</sub><br>**parrot** 0.1272<br><sub>Some kinds of parrot can live longer than**[ eighty]**</sub><br>**pinwheel** 0.1153 ◦<br><sub>**[Four]**</sub> |

</details>

<details><summary><b>.</b> <sub>token 46 · position 45 · id 13</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **zebra** 0.4255<br><sub>In picture books, the zebra**[ is]**</sub><br>**swimming** 0.4084<br><sub>Turning the head to breathe is a key part of swimming freestyle**[.]**</sub><br>**lion** 0.4036<br><sub>In many stories, the lion**[ is]**</sub> | **swimming** 0.1257<br><sub>Turning the head to breathe is a key part of swimming freestyle**[.]**</sub><br>**pinwheel** 0.1126<br><sub>Kids make a pinwheel in art class with paper, a pencil, and a pin**[.]**</sub><br>**peach** 0.1025<br><sub>An old Japanese tale tells of a peach**[ that]**</sub> |
| L14 | **owl** 0.4098<br><sub>In many stories, the owl is shown as wise and wearing glasses**[.]**</sub><br>**chess** 0.4040<br><sub>A computer first beat the world champion at chess in the nineties**[.]**</sub><br>**pumpkin** 0.4031 ◦<br><sub>In the autumn patch**[,]**</sub> | **truck** 0.1411<br><sub>Drivers of a long-haul truck often honk when children pump their arms**[.]**</sub><br>**swimming** 0.1387 ◦<br><sub>Goggles,**[ a]**</sub><br>**pumpkin** 0.1221 ◦<br><sub>In the autumn patch**[,]**</sub> |
| L21 | **monkey** 0.3429<br><sub>In many cartoons, a cheeky monkey steals hats and swings away laughing**[.]**</sub><br>**saxophone** 0.3316<br><sub>Cartoon cats in fancy hats sometimes play a cool saxophone tune**[.]**</sub><br>**robot** 0.3230<br><sub>A playwright first used the word robot in a story about machine workers**[.]**</sub> | **monkey** 0.1592<br><sub>In many cartoons, a cheeky monkey steals hats and swings away laughing**[.]**</sub><br>**robot** 0.1422<br><sub>A playwright first used the word robot in a story about machine workers**[.]**</sub><br>**banana** 0.1384<br><sub>In cartoons, someone always slips on a banana peel left on**[ the]**</sub> |
| L27 | **ambulance** 0.3360<br><sub>The word on the front of an ambulance is printed backward for mirrors**[.]**</sub><br>**truck** 0.3252<br><sub>Drivers of a long-haul truck often honk when children pump their arms**[.]**</sub><br>**monkey** 0.3234<br><sub>In many cartoons, a cheeky monkey steals hats and swings away laughing**[.]**</sub> | **monkey** 0.1374<br><sub>In many cartoons, a cheeky monkey steals hats and swings away laughing**[.]**</sub><br>**robot** 0.1228<br><sub>A playwright first used the word robot in a story about machine workers**[.]**</sub><br>**trumpet** 0.1178<br><sub>Fanfares on a shiny trumpet announce the queen in many fairy tale films**[.]**</sub> |

</details>

<details><summary><b>Use</b> <sub>token 47 · position 46 · id 5560</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **robot** 0.4043<br><sub>A playwright first used the word robot in a story about machine workers**[.]**</sub><br>**swimming** 0.3901<br><sub>Turning the head to breathe is a key part of swimming freestyle**[.]**</sub><br>**robot** 0.3803<br><sub>A playwright first used the word robot**[ in]**</sub> | **robot** 0.1957<br><sub>A playwright first used the word robot**[ in]**</sub><br>**basketball** 0.1734<br><sub>A teacher invented basketball**[ using]**</sub><br>**robot** 0.1683<br><sub>A playwright first used the word robot in a story about machine workers**[.]**</sub> |
| L14 | **helicopter** 0.4249 ◦<br><sub>Firefighters**[ use]**</sub><br>**basketball** 0.4223<br><sub>A teacher invented basketball**[ using]**</sub><br>**monkey** 0.4066<br><sub>A clever monkey can**[ use]**</sub> | **helicopter** 0.1998 ◦<br><sub>Firefighters**[ use]**</sub><br>**tennis** 0.1967<br><sub>Scoring in tennis**[ uses]**</sub><br>**skating** 0.1909 ◦<br><sub>Roller skates**[ use]**</sub> |
| L21 | **monkey** 0.3074 ◦<br><sub>In many cartoons,**[ a]**</sub><br>**monkey** 0.3063<br><sub>In many cartoons, a cheeky monkey steals hats and swings away laughing**[.]**</sub><br>**monkey** 0.2996 ◦<br><sub>In many cartoons**[,]**</sub> | **monkey** 0.1649<br><sub>In many cartoons, a cheeky monkey steals hats and swings away laughing**[.]**</sub><br>**banana** 0.1527<br><sub>In cartoons, someone always slips on a banana peel left on**[ the]**</sub><br>**banana** 0.1300<br><sub>In cartoons, someone always slips on a banana peel left on the floor**[.]**</sub> |
| L27 | **robot** 0.2833<br><sub>A playwright first used the word robot**[ in]**</sub><br>**ostrich** 0.2779 ◦<br><sub>Although it is a bird**[,]**</sub><br>**puzzle** 0.2776 ◦<br><sub>The picture on the box**[ shows]**</sub> | **monkey** 0.1489<br><sub>In many cartoons, a cheeky monkey steals hats and swings away laughing**[.]**</sub><br>**trampoline** 0.1259 ◦<br><sub>Parents remind kids that only one jumper at**[ a]**</sub><br>**karate** 0.1177<br><sub>On the islands of Okinawa, karate began hundreds**[ of]**</sub> |

</details>

<details><summary><b>the</b> <sub>token 48 · position 47 · id 279</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **strawberry** 0.4864 ◦<br><sub>At pick-your**[-]**</sub><br>**skating** 0.4772<br><sub>The earliest skating blades were carved from animal bones thousands**[ of]**</sub><br>**trampoline** 0.4657 ◦<br><sub>Parents remind kids that only one jumper at**[ a]**</sub> | **harp** 0.2852<br><sub>People have played the harp for thousands**[ of]**</sub><br>**trampoline** 0.2840 ◦<br><sub>Parents remind kids that only one jumper at**[ a]**</sub><br>**skating** 0.2833<br><sub>The earliest skating blades were carved from animal bones thousands**[ of]**</sub> |
| L14 | **harp** 0.4821<br><sub>People have played the harp for thousands**[ of]**</sub><br>**skating** 0.4733<br><sub>The earliest skating blades were carved from animal bones thousands**[ of]**</sub><br>**karate** 0.4547<br><sub>On the islands of Okinawa, karate began hundreds**[ of]**</sub> | **harp** 0.3108<br><sub>People have played the harp for thousands**[ of]**</sub><br>**karate** 0.3020<br><sub>On the islands of Okinawa, karate began hundreds**[ of]**</sub><br>**skating** 0.2864<br><sub>The earliest skating blades were carved from animal bones thousands**[ of]**</sub> |
| L21 | **banana** 0.2831<br><sub>In cartoons, someone always slips on a banana peel left on**[ the]**</sub><br>**monkey** 0.2827 ◦<br><sub>In many cartoons,**[ a]**</sub><br>**trampoline** 0.2825 ◦<br><sub>Parents remind kids that only one jumper at**[ a]**</sub> | **banana** 0.1677<br><sub>In cartoons, someone always slips on a banana peel left on**[ the]**</sub><br>**monkey** 0.1372<br><sub>In many cartoons, a cheeky monkey steals hats and swings away laughing**[.]**</sub><br>**trampoline** 0.1345 ◦<br><sub>Parents remind kids that only one jumper at**[ a]**</sub> |
| L27 | **trampoline** 0.3131 ◦<br><sub>Parents remind kids that only one jumper at**[ a]**</sub><br>**pinwheel** 0.3005<br><sub>People have made a pinwheel from paper and pins for hundreds**[ of]**</sub><br>**chess** 0.2982<br><sub>Uncles and nieces play chess by the fireplace on snowy after**[no]**</sub> | **trampoline** 0.2474 ◦<br><sub>Parents remind kids that only one jumper at**[ a]**</sub><br>**karate** 0.2321<br><sub>On the islands of Okinawa, karate began hundreds**[ of]**</sub><br>**pinwheel** 0.2292<br><sub>People have made a pinwheel from paper and pins for hundreds**[ of]**</sub> |

</details>

<details><summary><b>code</b> <sub>token 49 · position 48 · id 2082</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **puzzle** 0.3157 ●<br><sub>On rainy days, a**[ puzzle]**</sub><br>**puzzle** 0.2936 ●<br><sub>Solving a**[ puzzle]**</sub><br>**puzzle** 0.2845 ●<br><sub>Many people start a**[ puzzle]**</sub> | **xylophone** 0.1470 ◦<br><sub>Alphabet books often use**[ the]**</sub><br>**robot** 0.1279 ◦<br><sub>A playwright first used the**[ word]**</sub><br>**puzzle** 0.1191 ●<br><sub>On rainy days, a**[ puzzle]**</sub> |
| L14 | **guitar** 0.3600 ◦<br><sub>Around the**[ camp]**</sub><br>**drum** 0.3503 ◦<br><sub>Long ago, the**[ sound]**</sub><br>**ambulance** 0.3502<br><sub>Children learn to call for an ambulance by dialing the**[ emergency]**</sub> | **giraffe** 0.1341 ◦<br><sub>Many children first learn the**[ word]**</sub><br>**submarine** 0.1303<br><sub>From below the surface, the submarine crew peeks out through a peris**[cope]**</sub><br>**dominoes** 0.1300<br><sub>In many homes, a box of dominoes waits in the**[ game]**</sub> |
| L21 | **sofa** 0.3983 ◦<br><sub>Another**[ name]**</sub><br>**checkers** 0.3951 ◦<br><sub>A computer**[ program]**</sub><br>**puzzle** 0.3931 ◦<br><sub>Matching**[ colors]**</sub> | **gymnastics** 0.1357<br><sub>Judges give each gymnastics routine a**[ score]**</sub><br>**sofa** 0.1306 ◦<br><sub>Another**[ name]**</sub><br>**trumpet** 0.1284<br><sub>At military ceremonies, a lone trumpet plays the slow evening bugle**[ call]**</sub> |
| L27 | **sofa** 0.5019 ◦<br><sub>Another**[ name]**</sub><br>**robot** 0.4760 ◦<br><sub>A playwright first used the**[ word]**</sub><br>**puzzle** 0.4751 ◦<br><sub>Matching**[ colors]**</sub> | **sofa** 0.1352 ◦<br><sub>Another**[ name]**</sub><br>**tennis** 0.1266<br><sub>Scoring in tennis uses odd**[ words]**</sub><br>**hippo** 0.1182<br><sub>The name hippo comes from an old**[ word]**</sub> |

</details>

<details><summary><b>every</b> <sub>token 50 · position 49 · id 1475</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **eagle** 0.4307 ◦<br><sub>Reused**[ every]**</sub><br>**strawberry** 0.3996 ◦<br><sub>At pick-your-own farms, visitors fill baskets with**[ every]**</sub><br>**whistle** 0.3866<br><sub>A coach uses a whistle to start and stop**[ every]**</sub> | **eagle** 0.3018 ◦<br><sub>Reused**[ every]**</sub><br>**motorcycle** 0.2555 ◦<br><sub>**[Every]**</sub><br>**bed** 0.2555 ◦<br><sub>**[Every]**</sub> |
| L14 | **eagle** 0.5272 ◦<br><sub>Reused**[ every]**</sub><br>**whistle** 0.4809<br><sub>A coach uses a whistle to start and stop**[ every]**</sub><br>**swan** 0.4407 ◦<br><sub>In a famous ballet,**[ every]**</sub> | **eagle** 0.3560 ◦<br><sub>Reused**[ every]**</sub><br>**cherry** 0.3454 ◦<br><sub>**[Every]**</sub><br>**bed** 0.3454 ◦<br><sub>**[Every]**</sub> |
| L21 | **eagle** 0.7270 ◦<br><sub>Reused**[ every]**</sub><br>**gorilla** 0.6247<br><sub>A gorilla builds a fresh nest of leaves and branches**[ every]**</sub><br>**boat** 0.6040<br><sub>A ferry boat carries people and cars across rivers and bays**[ every]**</sub> | **eagle** 0.5735 ◦<br><sub>Reused**[ every]**</sub><br>**soccer** 0.4617<br><sub>Parents cheer from folding seats along the soccer sideline**[ every]**</sub><br>**gorilla** 0.4536<br><sub>A gorilla builds a fresh nest of leaves and branches**[ every]**</sub> |
| L27 | **eagle** 0.7500 ◦<br><sub>Reused**[ every]**</sub><br>**gorilla** 0.6586<br><sub>A gorilla builds a fresh nest of leaves and branches**[ every]**</sub><br>**boat** 0.6510<br><sub>A ferry boat carries people and cars across rivers and bays**[ every]**</sub> | **eagle** 0.5674 ◦<br><sub>Reused**[ every]**</sub><br>**gorilla** 0.4203<br><sub>A gorilla builds a fresh nest of leaves and branches**[ every]**</sub><br>**soccer** 0.4035<br><sub>Parents cheer from folding seats along the soccer sideline**[ every]**</sub> |

</details>

<details><summary><b>time</b> <sub>token 51 · position 50 · id 892</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **whistle** 0.3649<br><sub>A coach uses a whistle to start and stop**[ every]**</sub><br>**pinwheel** 0.3351<br><sub>At the county fair, a striped pinwheel twirls on**[ every]**</sub><br>**checkers** 0.3246 ◦<br><sub>Little brothers shout king me**[ whenever]**</sub> | **lemon** 0.1977 ◦<br><sub>Babies make funny faces the first**[ time]**</sub><br>**checkers** 0.1974 ◦<br><sub>Little brothers shout king me**[ whenever]**</sub><br>**eagle** 0.1860 ◦<br><sub>Reused every**[ year]**</sub> |
| L14 | **checkers** 0.3763 ◦<br><sub>Little brothers shout king me**[ whenever]**</sub><br>**whistle** 0.3586<br><sub>A coach uses a whistle to start and stop**[ every]**</sub><br>**boat** 0.3503 ◦<br><sub>Everyone wears a life jacket**[ when]**</sub> | **boat** 0.2004 ◦<br><sub>Everyone wears a life jacket**[ when]**</sub><br>**checkers** 0.1972 ◦<br><sub>Little brothers shout king me**[ whenever]**</sub><br>**lemon** 0.1708 ◦<br><sub>Babies make funny faces the first**[ time]**</sub> |
| L21 | **checkers** 0.5549 ◦<br><sub>Little brothers shout king me**[ whenever]**</sub><br>**lemon** 0.5162 ◦<br><sub>Babies make funny faces the first**[ time]**</sub><br>**hippo** 0.4856 ◦<br><sub>Kids clap**[ when]**</sub> | **checkers** 0.3046 ◦<br><sub>Little brothers shout king me**[ whenever]**</sub><br>**lemon** 0.3014 ◦<br><sub>Babies make funny faces the first**[ time]**</sub><br>**tiger** 0.2175 ◦<br><sub>Everyone holds their breath**[ when]**</sub> |
| L27 | **lemon** 0.5609 ◦<br><sub>Babies make funny faces the first**[ time]**</sub><br>**checkers** 0.5434 ◦<br><sub>Little brothers shout king me**[ whenever]**</sub><br>**taxi** 0.5264<br><sub>The light on top of a taxi turns on**[ when]**</sub> | **lemon** 0.2087 ◦<br><sub>Babies make funny faces the first**[ time]**</sub><br>**checkers** 0.1883 ◦<br><sub>Little brothers shout king me**[ whenever]**</sub><br>**tiger** 0.1766 ◦<br><sub>Everyone holds their breath**[ when]**</sub> |

</details>

<details><summary><b>you</b> <sub>token 52 · position 51 · id 499</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **lemon** 0.3613 ◦<br><sub>Babies make funny faces the first time**[ they]**</sub><br>**van** 0.3374 ◦<br><sub>Kids race outside when**[ they]**</sub><br>**strawberry** 0.3367<br><sub>At pick-your-own farms, visitors fill baskets with every ripe strawberry**[ they]**</sub> | **strawberry** 0.2026<br><sub>At pick-your-own farms, visitors fill baskets with every ripe strawberry**[ they]**</sub><br>**lemon** 0.2020 ◦<br><sub>Babies make funny faces the first time**[ they]**</sub><br>**marbles** 0.1971<br><sub>Grandpa teaches the kids to shoot marbles the way**[ he]**</sub> |
| L14 | **seesaw** 0.3292 ◦<br><sub>Kids sing a rhyme as**[ they]**</sub><br>**onion** 0.3124<br><sub>Cooks at the grill fry onion rings until**[ they]**</sub><br>**tambourine** 0.3095<br><sub>Singers sometimes tap a tambourine against their palm while**[ they]**</sub> | **seesaw** 0.1658 ◦<br><sub>Kids sing a rhyme as**[ they]**</sub><br>**lemon** 0.1320 ◦<br><sub>Babies make funny faces the first time**[ they]**</sub><br>**chair** 0.1261 ◦<br><sub>Grandpa reads stories aloud from**[ his]**</sub> |
| L21 | **tambourine** 0.4036<br><sub>Singers sometimes tap a tambourine against their palm while**[ they]**</sub><br>**doll** 0.3794<br><sub>Some kinds of doll have eyes that close when**[ they]**</sub><br>**skating** 0.3688 ◦<br><sub>Friends hold hands and laugh when**[ they]**</sub> | **tambourine** 0.1852<br><sub>Singers sometimes tap a tambourine against their palm while**[ they]**</sub><br>**koala** 0.1766 ◦<br><sub>Guides ask everyone to**[ whisper]**</sub><br>**doll** 0.1763<br><sub>Some kinds of doll have eyes that close when**[ they]**</sub> |
| L27 | **tambourine** 0.4781<br><sub>Singers sometimes tap a tambourine against their palm while**[ they]**</sub><br>**skating** 0.4690 ◦<br><sub>Friends hold hands and laugh when**[ they]**</sub><br>**van** 0.4659 ◦<br><sub>Kids race outside when**[ they]**</sub> | **tambourine** 0.1728<br><sub>Singers sometimes tap a tambourine against their palm while**[ they]**</sub><br>**doll** 0.1418<br><sub>Some kinds of doll have eyes that close when**[ they]**</sub><br>**gorilla** 0.1205<br><sub>Scientists have taught a gorilla to use sign language**[ to]**</sub> |

</details>

<details><summary><b>mention</b> <sub>token 53 · position 52 · id 6420</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **van** 0.2599 ◦<br><sub>Kids race outside when they**[ hear]**</sub><br>**robot** 0.2550 ◦<br><sub>A playwright first used the**[ word]**</sub><br>**strawberry** 0.2322<br><sub>At pick-your-own farms, visitors fill baskets with every ripe strawberry they**[ find]**</sub> | **robot** 0.1685 ◦<br><sub>A playwright first used the**[ word]**</sub><br>**table** 0.1622<br><sub>Everyone gathers around the table to share meals and talk**[ about]**</sub><br>**robot** 0.1584<br><sub>A playwright first used the word robot in a story**[ about]**</sub> |
| L14 | **robot** 0.2730<br><sub>A playwright first used the word robot in a story**[ about]**</sub><br>**van** 0.2610 ◦<br><sub>Kids race outside when they**[ hear]**</sub><br>**robot** 0.2584 ◦<br><sub>A playwright first used the**[ word]**</sub> | **robot** 0.1738<br><sub>A playwright first used the word robot in a story**[ about]**</sub><br>**robot** 0.1317 ◦<br><sub>A playwright first used the**[ word]**</sub><br>**table** 0.1291<br><sub>Everyone gathers around the table to share meals and talk**[ about]**</sub> |
| L21 | **sofa** 0.5498 ◦<br><sub>Another name**[ for]**</sub><br>**sofa** 0.5240 ◦<br><sub>Another name for**[ a]**</sub><br>**ambulance** 0.5213 ◦<br><sub>The word on the front**[ of]**</sub> | **ukulele** 0.1630<br><sub>The name ukulele is often said to**[ mean]**</sub><br>**trumpet** 0.1574<br><sub>Fanfares on a shiny trumpet**[ announce]**</sub><br>**whistle** 0.1551<br><sub>A dog whistle makes a sound so high that people cannot**[ hear]**</sub> |
| L27 | **peach** 0.5521 ◦<br><sub>A deep groove runs down one side**[ of]**</sub><br>**ambulance** 0.5494 ◦<br><sub>The word on the front**[ of]**</sub><br>**broccoli** 0.5484 ◦<br><sub>Some kids**[ call]**</sub> | **sofa** 0.1169 ◦<br><sub>Another name for**[ a]**</sub><br>**checkers** 0.1161 ◦<br><sub>In Britain and many other countries, people**[ call]**</sub><br>**piano** 0.1117<br><sub>The piano was**[ named]**</sub> |

</details>

<details><summary><b>it</b> <sub>token 54 · position 53 · id 433</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **whistle** 0.3884<br><sub>A dog whistle makes a sound so high that people cannot hear**[ it]**</sub><br>**tambourine** 0.3252<br><sub>A tambourine player taps**[ it]**</sub><br>**yo-yo** 0.3184<br><sub>Astronauts have taken a yo-yo into space to see how**[ it]**</sub> | **whistle** 0.2666<br><sub>A dog whistle makes a sound so high that people cannot hear**[ it]**</sub><br>**marbles** 0.1980<br><sub>On playground dirt, kids draw a circle and set their marbles inside**[ it]**</sub><br>**robot** 0.1919<br><sub>A playwright first used the word robot**[ in]**</sub> |
| L14 | **tambourine** 0.3174<br><sub>A tambourine player taps**[ it]**</sub><br>**canoe** 0.3111 ◦<br><sub>Families spot**[ her]**</sub><br>**robot** 0.3018 ●<br><sub>A playwright first used the word**[ robot]**</sub> | **hippo** 0.1204<br><sub>The name hippo comes from an old word meaning**[ river]**</sub><br>**robot** 0.1173 ●<br><sub>A playwright first used the word**[ robot]**</sub><br>**owl** 0.1159<br><sub>Baby owl chicks are called ow**[lets]**</sub> |
| L21 | **flute** 0.5420 ◦<br><sub>A player blows across the hole, not into**[ it]**</sub><br>**basketball** 0.5209<br><sub>A basketball is orange and bumpy with thin black lines around**[ it]**</sub><br>**violin** 0.5172<br><sub>Young students often begin with a tiny violin sized just for**[ them]**</sub> | **marbles** 0.2046<br><sub>On playground dirt, kids draw a circle and set their marbles inside**[ it]**</sub><br>**flute** 0.2030 ◦<br><sub>A player blows across the hole, not into**[ it]**</sub><br>**basketball** 0.1843<br><sub>A basketball is orange and bumpy with thin black lines around**[ it]**</sub> |
| L27 | **flute** 0.5315 ◦<br><sub>A player blows across the hole, not into**[ it]**</sub><br>**marbles** 0.5209<br><sub>On playground dirt, kids draw a circle and set their marbles inside**[ it]**</sub><br>**chess** 0.5162<br><sub>A computer first beat the world champion at chess in the nin**[eties]**</sub> | **tambourine** 0.1433<br><sub>A tambourine player taps**[ it]**</sub><br>**robot** 0.1357 ●<br><sub>A playwright first used the word**[ robot]**</sub><br>**marbles** 0.1325<br><sub>On playground dirt, kids draw a circle and set their marbles inside**[ it]**</sub> |

</details>

<details><summary><b>.</b> <sub>token 55 · position 54 · id 13</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **whistle** 0.3343<br><sub>A coach uses a whistle to start and stop every drill**[.]**</sub><br>**xylophone** 0.3103<br><sub>Alphabet books often use the xylophone for the hard letter X**[.]**</sub><br>**tennis** 0.3066<br><sub>Scoring in tennis uses odd words like love, deuce, and advantage**[.]**</sub> | **xylophone** 0.1513<br><sub>Alphabet books often use the xylophone for the hard letter X**[.]**</sub><br>**whistle** 0.1507<br><sub>A coach uses a whistle to start and stop every drill**[.]**</sub><br>**tennis** 0.1385<br><sub>Scoring in tennis uses odd words like love, deuce, and advantage**[.]**</sub> |
| L14 | **tambourine** 0.1945<br><sub>The jingles on a tambourine are called zils**[,]**</sub><br>**swan** 0.1841<br><sub>A baby swan is called a cygnet**[ and]**</sub><br>**koala** 0.1788<br><sub>Each young koala, called a**[ jo]**</sub> | **tennis** 0.1114<br><sub>Scoring in tennis uses odd words like love, deuce,**[ and]**</sub><br>**swan** 0.1076<br><sub>A baby swan is called a cygnet**[ and]**</sub><br>**tambourine** 0.1067<br><sub>The jingles on a tambourine are called zils**[,]**</sub> |
| L21 | **drum** 0.3593<br><sub>At the school concert, the drum player counts in the first song**[.]**</sub><br>**motorcycle** 0.3569 ◦<br><sub>The rider**[ of]**</sub><br>**hippo** 0.3566<br><sub>At night, the hippo leaves the river to graze on grass**[.]**</sub> | **kite** 0.1428 ◦<br><sub>Families pack snacks and spend windy after**[no]**</sub><br>**whistle** 0.1217<br><sub>A coach uses a whistle to start and stop every drill**[.]**</sub><br>**chess** 0.1191<br><sub>Uncles and nieces play chess by the fireplace on snowy after**[no]**</sub> |
| L27 | **chess** 0.2714<br><sub>Uncles and nieces play chess by the fireplace on snowy after**[no]**</sub><br>**trampoline** 0.2602 ◦<br><sub>Parents remind kids that only one jumper at**[ a]**</sub><br>**ambulance** 0.2392<br><sub>The word on the front of an ambulance is printed backward for mirrors**[.]**</sub> | **chess** 0.2093<br><sub>Uncles and nieces play chess by the fireplace on snowy after**[no]**</sub><br>**trampoline** 0.1868 ◦<br><sub>Parents remind kids that only one jumper at**[ a]**</sub><br>**pinwheel** 0.1697<br><sub>People have made a pinwheel from paper and pins for hundreds**[ of]**</sub> |

</details>

### Word by word: the reply

<details><summary><b>As</b> <sub>token 61 · position 60 · id 2170</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.6656 ◦<br><sub>**[As]**</sub><br>**violin** 0.4802 ◦<br><sub>As**[ the]**</sub><br>**giraffe** 0.4738 ◦<br><sub>**[In]**</sub> | **violin** 0.4984 ◦<br><sub>**[As]**</sub><br>**van** 0.2637<br><sub>An ice cream van plays a cheerful tune**[ as]**</sub><br>**violin** 0.2449 ◦<br><sub>As**[ the]**</sub> |
| L14 | **violin** 0.5228 ◦<br><sub>**[As]**</sub><br>**violin** 0.4752 ◦<br><sub>As**[ the]**</sub><br>**van** 0.4190<br><sub>An ice cream van plays a cheerful tune**[ as]**</sub> | **violin** 0.4321 ◦<br><sub>**[As]**</sub><br>**baseball** 0.2893<br><sub>The batter swings a wooden bat to hit the baseball**[ as]**</sub><br>**violin** 0.2645 ◦<br><sub>As**[ the]**</sub> |
| L21 | **violin** 0.4656 ◦<br><sub>**[As]**</sub><br>**van** 0.4570<br><sub>An ice cream van plays a cheerful tune**[ as]**</sub><br>**koala** 0.4305<br><sub>Sharp curved claws help the koala grip tree trunks**[ as]**</sub> | **violin** 0.4000 ◦<br><sub>**[As]**</sub><br>**koala** 0.3569<br><sub>Sharp curved claws help the koala grip tree trunks**[ as]**</sub><br>**seesaw** 0.3379 ◦<br><sub>Kids sing a rhyme**[ as]**</sub> |
| L27 | **van** 0.4003<br><sub>An ice cream van plays a cheerful tune**[ as]**</sub><br>**violin** 0.3821 ◦<br><sub>**[As]**</sub><br>**koala** 0.3514<br><sub>Sharp curved claws help the koala grip tree trunks**[ as]**</sub> | **violin** 0.2848 ◦<br><sub>**[As]**</sub><br>**koala** 0.2647<br><sub>Sharp curved claws help the koala grip tree trunks**[ as]**</sub><br>**van** 0.2587<br><sub>An ice cream van plays a cheerful tune**[ as]**</sub> |

</details>

<details><summary><b>I</b> <sub>token 62 · position 61 · id 358</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **van** 0.4511<br><sub>An ice cream van plays a cheerful tune as**[ it]**</sub><br>**violin** 0.4437 ◦<br><sub>As**[ the]**</sub><br>**flute** 0.4171 ◦<br><sub>On quiet mountain hillsides,**[ she]**</sub> | **van** 0.2555<br><sub>An ice cream van plays a cheerful tune as**[ it]**</sub><br>**tambourine** 0.2451<br><sub>At street festivals, dancers carry a tambourine as**[ they]**</sub><br>**koala** 0.2366<br><sub>Sharp curved claws help the koala grip tree trunks as**[ it]**</sub> |
| L14 | **seesaw** 0.4311 ◦<br><sub>Kids sing a rhyme as**[ they]**</sub><br>**van** 0.4266<br><sub>An ice cream van plays a cheerful tune as**[ it]**</sub><br>**flute** 0.4191 ◦<br><sub>On quiet mountain hillsides,**[ she]**</sub> | **seesaw** 0.2035 ◦<br><sub>Kids sing a rhyme as**[ they]**</sub><br>**bed** 0.2006<br><sub>A water bed is filled with water and wobbles when**[ you]**</sub><br>**flute** 0.2004 ◦<br><sub>On quiet mountain hillsides,**[ she]**</sub> |
| L21 | **seesaw** 0.4181 ◦<br><sub>Kids sing a rhyme as**[ they]**</sub><br>**submarine** 0.3914<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**van** 0.3796<br><sub>An ice cream van plays a cheerful tune as**[ it]**</sub> | **seesaw** 0.2153 ◦<br><sub>Kids sing a rhyme as**[ they]**</sub><br>**tiger** 0.1967<br><sub>A tiger moves**[ quietly]**</sub><br>**van** 0.1870<br><sub>An ice cream van plays a cheerful tune as**[ it]**</sub> |
| L27 | **submarine** 0.3054<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**golf** 0.2947 ◦<br><sub>An astronaut**[ once]**</sub><br>**harmonica** 0.2947 ◦<br><sub>An astronaut**[ once]**</sub> | **golf** 0.1803 ◦<br><sub>An astronaut**[ once]**</sub><br>**harmonica** 0.1803 ◦<br><sub>An astronaut**[ once]**</sub><br>**submarine** 0.1768<br><sub>From below the surface, the submarine**[ crew]**</sub> |

</details>

<details><summary><b>received</b> <sub>token 63 · position 62 · id 4036</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **harp** 0.3152<br><sub>At weddings, soft harp music often plays as guests**[ find]**</sub><br>**kite** 0.3129 ◦<br><sub>Weather scientists once**[ sent]**</sub><br>**violin** 0.2872 ◦<br><sub>As**[ the]**</sub> | **harp** 0.1879<br><sub>At weddings, soft harp music often plays as guests**[ find]**</sub><br>**kite** 0.1492 ◦<br><sub>Weather scientists once**[ sent]**</sub><br>**shelf** 0.1437 ◦<br><sub>Dad**[ needed]**</sub> |
| L14 | **robin** 0.3525<br><sub>Tilting its head, the robin listens**[ for]**</sub><br>**van** 0.3506 ◦<br><sub>Kids race outside when they**[ hear]**</sub><br>**owl** 0.3435 ◦<br><sub>Campers listen quietly**[ for]**</sub> | **truck** 0.1489 ◦<br><sub>With a loud beep,**[ the]**</sub><br>**scooter** 0.1465 ◦<br><sub>To**[ get]**</sub><br>**robin** 0.1415<br><sub>Tilting its head, the robin listens**[ for]**</sub> |
| L21 | **rocket** 0.3265<br><sub>At the launch pad, a rocket stands upright, waiting**[ for]**</sub><br>**owl** 0.3134 ◦<br><sub>Campers listen quietly**[ for]**</sub><br>**truck** 0.2939 ◦<br><sub>With a loud beep**[,]**</sub> | **owl** 0.1971 ◦<br><sub>Campers listen quietly**[ for]**</sub><br>**rocket** 0.1828<br><sub>At the launch pad, a rocket stands upright, waiting**[ for]**</sub><br>**truck** 0.1678 ◦<br><sub>With a loud beep**[,]**</sub> |
| L27 | **truck** 0.3256 ◦<br><sub>With a loud beep**[,]**</sub><br>**rocket** 0.3250<br><sub>At the launch pad, a rocket stands upright, waiting**[ for]**</sub><br>**owl** 0.3223 ◦<br><sub>Campers listen quietly**[ for]**</sub> | **rocket** 0.1584<br><sub>At the launch pad, a rocket stands upright, waiting**[ for]**</sub><br>**kite** 0.1543 ◦<br><sub>Weather scientists once**[ sent]**</sub><br>**owl** 0.1540 ◦<br><sub>Campers listen quietly**[ for]**</sub> |

</details>

<details><summary><b>the</b> <sub>token 64 · position 63 · id 279</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **van** 0.5246<br><sub>In the school parking lot, a van waits to carry**[ the]**</sub><br>**van** 0.4959 ◦<br><sub>Kids race outside when they hear**[ the]**</sub><br>**shelf** 0.4674 ◦<br><sub>Dad needed a ladder to reach**[ the]**</sub> | **van** 0.1911<br><sub>In the school parking lot, a van waits to carry**[ the]**</sub><br>**van** 0.1610 ◦<br><sub>Kids race outside when they hear**[ the]**</sub><br>**baseball** 0.1473 ◦<br><sub>A pitcher throws**[ the]**</sub> |
| L14 | **van** 0.4970 ◦<br><sub>Kids race outside when they hear**[ the]**</sub><br>**rocket** 0.4797<br><sub>At the launch pad, a rocket stands upright, waiting for**[ the]**</sub><br>**truck** 0.4751 ◦<br><sub>With a loud beep,**[ the]**</sub> | **truck** 0.1745 ◦<br><sub>With a loud beep,**[ the]**</sub><br>**submarine** 0.1596<br><sub>From below the surface, the submarine crew peeks out through**[ a]**</sub><br>**canoe** 0.1369<br><sub>With gentle strokes, the canoe slips silently across**[ the]**</sub> |
| L21 | **rocket** 0.4091<br><sub>At the launch pad, a rocket stands upright, waiting for**[ the]**</sub><br>**owl** 0.4009 ◦<br><sub>Campers listen quietly for**[ the]**</sub><br>**truck** 0.3919 ◦<br><sub>With a loud beep,**[ the]**</sub> | **owl** 0.2149 ◦<br><sub>Campers listen quietly for**[ the]**</sub><br>**truck** 0.2128 ◦<br><sub>With a loud beep,**[ the]**</sub><br>**rocket** 0.2059<br><sub>At the launch pad, a rocket stands upright, waiting for**[ the]**</sub> |
| L27 | **rocket** 0.3147<br><sub>At the launch pad, a rocket stands upright, waiting for**[ the]**</sub><br>**ambulance** 0.3084<br><sub>At the fire station, an ambulance waits ready for the**[ next]**</sub><br>**truck** 0.3028 ◦<br><sub>With a loud beep,**[ the]**</sub> | **ambulance** 0.1751<br><sub>At the fire station, an ambulance waits ready for the**[ next]**</sub><br>**kite** 0.1638 ◦<br><sub>Weather scientists once**[ sent]**</sub><br>**truck** 0.1637 ◦<br><sub>With a loud beep,**[ the]**</sub> |

</details>

<details><summary><b>encrypted</b> <sub>token 65 · position 64 · id 25461</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **bus** 0.3220<br><sub>Inside the bus, rows of**[ padded]**</sub><br>**broccoli** 0.3043 ◦<br><sub>Parents often hide**[ chopped]**</sub><br>**motorcycle** 0.2921<br><sub>The rider of a motorcycle sits on a**[ padded]**</sub> | **ambulance** 0.1337<br><sub>The word on the front of an ambulance is printed**[ backward]**</sub><br>**bus** 0.1247<br><sub>Inside the bus, rows of**[ padded]**</sub><br>**skating** 0.1210<br><sub>Ice skates have thin metal blades for skating on**[ frozen]**</sub> |
| L14 | **ambulance** 0.3169<br><sub>Children learn to call for an ambulance by dialing the**[ emergency]**</sub><br>**rocket** 0.3101<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub><br>**hippo** 0.3019<br><sub>Zoo visitors can watch a hippo through an**[ underwater]**</sub> | **ambulance** 0.1450 ◦<br><sub>On**[ remote]**</sub><br>**rocket** 0.1430<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub><br>**zebra** 0.1374<br><sub>On the savanna, a zebra shows off its**[ striped]**</sub> |
| L21 | **ambulance** 0.3232<br><sub>Children learn to call for an ambulance by dialing the**[ emergency]**</sub><br>**truck** 0.3107 ◦<br><sub>With a loud beep,**[ the]**</sub><br>**archery** 0.3043 ◦<br><sub>Pulling the string back and letting go sends**[ an]**</sub> | **archery** 0.1806 ◦<br><sub>Pulling the string back and letting go sends**[ an]**</sub><br>**ambulance** 0.1686<br><sub>Children learn to call for an ambulance by dialing the**[ emergency]**</sub><br>**kite** 0.1575 ◦<br><sub>Weather scientists once**[ sent]**</sub> |
| L27 | **ambulance** 0.3111<br><sub>Children learn to call for an ambulance by dialing the**[ emergency]**</sub><br>**kite** 0.2786 ◦<br><sub>Weather scientists once sent**[ a]**</sub><br>**rocket** 0.2768<br><sub>At the launch pad, a rocket stands upright, waiting for the**[ countdown]**</sub> | **kite** 0.1722 ◦<br><sub>Weather scientists once**[ sent]**</sub><br>**kite** 0.1670 ◦<br><sub>Weather scientists once sent**[ a]**</sub><br>**ambulance** 0.1533<br><sub>Children learn to call for an ambulance by dialing the**[ emergency]**</sub> |

</details>

<details><summary><b>message</b> <sub>token 66 · position 65 · id 1984</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **trumpet** 0.3546 ◦<br><sub>Buzzing lips against the brass mouth**[piece]**</sub><br>**violin** 0.3389<br><sub>As the bow glides across its strings, the violin sings a sweet**[ note]**</sub><br>**parrot** 0.3373 ◦<br><sub>In pirate**[ stories]**</sub> | **drum** 0.1567<br><sub>Long ago, the sound of a drum carried**[ news]**</sub><br>**kite** 0.1393 ◦<br><sub>Weather scientists once**[ sent]**</sub><br>**drum** 0.1389<br><sub>Long ago, the sound of a drum carried news**[ between]**</sub> |
| L14 | **peach** 0.3935 ◦<br><sub>At the summer**[ market]**</sub><br>**drum** 0.3878<br><sub>Long ago, the sound of a drum carried**[ news]**</sub><br>**van** 0.3828 ◦<br><sub>Kids race outside when they hear the**[ music]**</sub> | **trumpet** 0.1663<br><sub>A cone-shaped mute in the bell gives the trumpet a**[ m]**</sub><br>**drum** 0.1553<br><sub>Long ago, the sound of a drum carried**[ news]**</sub><br>**puzzle** 0.1481 ◦<br><sub>In the newspaper**[,]**</sub> |
| L21 | **lamp** 0.3551 ◦<br><sub>In an old**[ story]**</sub><br>**drum** 0.3494<br><sub>Long ago, the sound of a drum carried**[ news]**</sub><br>**ambulance** 0.3493<br><sub>At the fire station, an ambulance waits ready for the next**[ call]**</sub> | **drum** 0.2075<br><sub>Long ago, the sound of a drum carried**[ news]**</sub><br>**owl** 0.1868<br><sub>An owl hoots softly from the treetops to call to its**[ mate]**</sub><br>**lamp** 0.1750 ◦<br><sub>In an old**[ story]**</sub> |
| L27 | **lamp** 0.3625 ◦<br><sub>In an old**[ story]**</sub><br>**ostrich** 0.3515 ◦<br><sub>Despite the old**[ saying]**</sub><br>**lion** 0.3480 ◦<br><sub>In many**[ stories]**</sub> | **lamp** 0.1927 ◦<br><sub>In an old**[ story]**</sub><br>**taxi** 0.1856<br><sub>A city taxi is often painted yellow with a**[ sign]**</sub><br>**ostrich** 0.1750 ◦<br><sub>Despite the old**[ saying]**</sub> |

</details>

<details><summary><b>,</b> <sub>token 67 · position 66 · id 11</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.5285 ◦<br><sub>As the bow glides across its strings**[,]**</sub><br>**ambulance** 0.4202 ◦<br><sub>During school visits**[,]**</sub><br>**zebra** 0.4040 ◦<br><sub>When it senses trouble**[,]**</sub> | **violin** 0.3000 ◦<br><sub>As the bow glides across its strings**[,]**</sub><br>**zebra** 0.1750 ◦<br><sub>When it senses trouble**[,]**</sub><br>**ambulance** 0.1688 ◦<br><sub>During school visits**[,]**</sub> |
| L14 | **violin** 0.4482 ◦<br><sub>As the bow glides across its strings**[,]**</sub><br>**puzzle** 0.4215 ◦<br><sub>In the newspaper**[,]**</sub><br>**truck** 0.4213 ◦<br><sub>With a loud beep**[,]**</sub> | **violin** 0.1664 ◦<br><sub>As the bow glides across its strings**[,]**</sub><br>**taxi** 0.1556 ◦<br><sub>When someone waves from the curb**[,]**</sub><br>**puzzle** 0.1555 ◦<br><sub>In the newspaper**[,]**</sub> |
| L21 | **truck** 0.4744 ◦<br><sub>With a loud beep**[,]**</sub><br>**taxi** 0.4664<br><sub>Inside the taxi**[,]**</sub><br>**airplane** 0.4630 ◦<br><sub>From the window seat**[,]**</sub> | **truck** 0.1983 ◦<br><sub>With a loud beep**[,]**</sub><br>**puzzle** 0.1841 ◦<br><sub>In the newspaper**[,]**</sub><br>**submarine** 0.1828<br><sub>From below the surface, the submarine crew peeks out through a periscope**[.]**</sub> |
| L27 | **truck** 0.4652 ◦<br><sub>With a loud beep**[,]**</sub><br>**submarine** 0.4266 ◦<br><sub>At the naval base**[,]**</sub><br>**puzzle** 0.4221 ◦<br><sub>In the newspaper**[,]**</sub> | **submarine** 0.1878<br><sub>From below the surface, the submarine crew peeks out through a periscope**[.]**</sub><br>**truck** 0.1737 ◦<br><sub>With a loud beep**[,]**</sub><br>**submarine** 0.1571 ◦<br><sub>At the naval base**[,]**</sub> |

</details>

<details><summary><b>I</b> <sub>token 68 · position 67 · id 358</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.4325 ◦<br><sub>As the bow glides across its strings,**[ the]**</sub><br>**flute** 0.4212 ◦<br><sub>On quiet mountain hillsides,**[ she]**</sub><br>**gorilla** 0.4034 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub> | **flute** 0.1900 ◦<br><sub>On quiet mountain hillsides,**[ she]**</sub><br>**trampoline** 0.1688<br><sub>Landing softly on the trampoline mat springs**[ you]**</sub><br>**rhino** 0.1666 ◦<br><sub>**[You]**</sub> |
| L14 | **flute** 0.3802 ◦<br><sub>On quiet mountain hillsides,**[ she]**</sub><br>**balloon** 0.3678 ◦<br><sub>High over the countryside,**[ a]**</sub><br>**saxophone** 0.3642 ◦<br><sub>On late-night city streets,**[ a]**</sub> | **flute** 0.1639 ◦<br><sub>On quiet mountain hillsides,**[ she]**</sub><br>**peach** 0.1473<br><sub>Biting into a ripe peach sends sweet juice running down**[ your]**</sub><br>**watermelon** 0.1433<br><sub>A cold watermelon slice drips sweet juice down**[ your]**</sub> |
| L21 | **submarine** 0.3756<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**lemon** 0.3275 ◦<br><sub>Sailors long**[ ago]**</sub><br>**puzzle** 0.3146<br><sub>Many people start a puzzle**[ by]**</sub> | **submarine** 0.1652<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**canoe** 0.1468 ◦<br><sub>Long ago,**[ people]**</sub><br>**lemon** 0.1465 ◦<br><sub>Sailors long**[ ago]**</sub> |
| L27 | **submarine** 0.3248<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**golf** 0.3072 ◦<br><sub>An astronaut**[ once]**</sub><br>**harmonica** 0.3072 ◦<br><sub>An astronaut**[ once]**</sub> | **submarine** 0.1986<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**gorilla** 0.1643 ◦<br><sub>Scientists**[ have]**</sub><br>**harmonica** 0.1548 ◦<br><sub>An astronaut**[ once]**</sub> |

</details>

<details><summary><b>knew</b> <sub>token 69 · position 68 · id 7020</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **taxi** 0.3923<br><sub>The driver of a taxi**[ knows]**</sub><br>**watermelon** 0.3207<br><sub>Tapping a watermelon and hearing a hollow thump tells**[ you]**</sub><br>**taxi** 0.3192<br><sub>The driver of a taxi knows**[ the]**</sub> | **taxi** 0.3007<br><sub>The driver of a taxi**[ knows]**</sub><br>**taxi** 0.2368<br><sub>The driver of a taxi knows**[ the]**</sub><br>**watermelon** 0.2230<br><sub>Tapping a watermelon and hearing a hollow thump tells**[ you]**</sub> |
| L14 | **taxi** 0.3523<br><sub>The driver of a taxi**[ knows]**</sub><br>**rocket** 0.3159<br><sub>At the launch pad, a rocket stands upright,**[ waiting]**</sub><br>**strawberry** 0.3021 ◦<br><sub>Scientists**[ say]**</sub> | **taxi** 0.2866<br><sub>The driver of a taxi**[ knows]**</sub><br>**taxi** 0.1877<br><sub>The driver of a taxi knows**[ the]**</sub><br>**watermelon** 0.1871<br><sub>Tapping a watermelon and hearing a hollow thump tells**[ you]**</sub> |
| L21 | **taxi** 0.3764<br><sub>The driver of a taxi**[ knows]**</sub><br>**watermelon** 0.3300<br><sub>Tapping a watermelon and hearing a hollow thump tells**[ you]**</sub><br>**robin** 0.2807 ◦<br><sub>Many people**[ think]**</sub> | **taxi** 0.3089<br><sub>The driver of a taxi**[ knows]**</sub><br>**watermelon** 0.2414<br><sub>Tapping a watermelon and hearing a hollow thump tells**[ you]**</sub><br>**robin** 0.1941 ◦<br><sub>Many people**[ think]**</sub> |
| L27 | **taxi** 0.2755<br><sub>The driver of a taxi**[ knows]**</sub><br>**watermelon** 0.2698<br><sub>Tapping a watermelon and hearing a hollow thump tells**[ you]**</sub><br>**truck** 0.2513 ◦<br><sub>With a loud beep**[,]**</sub> | **taxi** 0.1650<br><sub>The driver of a taxi**[ knows]**</sub><br>**watermelon** 0.1555<br><sub>Tapping a watermelon and hearing a hollow thump tells**[ you]**</sub><br>**submarine** 0.1354<br><sub>From below the surface, the submarine crew peeks out through a periscope**[.]**</sub> |

</details>

<details><summary><b>that</b> <sub>token 70 · position 69 · id 430</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **trampoline** 0.4320 ◦<br><sub>Parents remind kids**[ that]**</sub><br>**kangaroo** 0.4090 ◦<br><sub>Road signs in Australia warn drivers**[ that]**</sub><br>**violin** 0.3468 ◦<br><sub>As the bow glides across its strings,**[ the]**</sub> | **trampoline** 0.3135 ◦<br><sub>Parents remind kids**[ that]**</sub><br>**kangaroo** 0.2771 ◦<br><sub>Road signs in Australia warn drivers**[ that]**</sub><br>**watermelon** 0.2449<br><sub>Tapping a watermelon and hearing a hollow thump tells you it**[ is]**</sub> |
| L14 | **kangaroo** 0.3740 ◦<br><sub>Road signs in Australia warn drivers**[ that]**</sub><br>**owl** 0.3377 ◦<br><sub>In many stories,**[ the]**</sub><br>**lion** 0.3377 ◦<br><sub>In many stories,**[ the]**</sub> | **kangaroo** 0.2111 ◦<br><sub>Road signs in Australia warn drivers**[ that]**</sub><br>**trampoline** 0.1753 ◦<br><sub>Parents remind kids**[ that]**</sub><br>**swan** 0.1202 ◦<br><sub>Black feathers and a red bill make**[ the]**</sub> |
| L21 | **submarine** 0.3082 ◦<br><sub>At the naval base**[,]**</sub><br>**truck** 0.3069 ◦<br><sub>With a loud beep**[,]**</sub><br>**rocket** 0.3054 ◦<br><sub>At the launch pad**[,]**</sub> | **kangaroo** 0.1688 ◦<br><sub>Road signs in Australia warn drivers**[ that]**</sub><br>**trampoline** 0.1588 ◦<br><sub>Parents remind kids**[ that]**</sub><br>**submarine** 0.1473<br><sub>Deep below the ocean waves, a submarine travels quietly through the dark**[.]**</sub> |
| L27 | **ambulance** 0.2334<br><sub>Children learn to call for an ambulance by dial**[ing]**</sub><br>**submarine** 0.2282 ◦<br><sub>At the naval base**[,]**</sub><br>**truck** 0.2258 ◦<br><sub>With a loud beep**[,]**</sub> | **ambulance** 0.1349<br><sub>Children learn to call for an ambulance by dial**[ing]**</sub><br>**submarine** 0.1179<br><sub>From below the surface, the submarine crew peeks out through a periscope**[.]**</sub><br>**submarine** 0.1076 ◦<br><sub>At the naval base**[,]**</sub> |

</details>

<details><summary><b>␣</b> <sub>token 71 · position 70 · id 220</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **penguin** 0.3647 ◦<br><sub>Like a tiny waiter in a tuxedo, the**[ p]**</sub><br>**penguin** 0.3584 ◦<br><sub>Many kinds of**[ p]**</sub><br>**cello** 0.3519 ◦<br><sub>Many people say the**[ c]**</sub> | **xylophone** 0.1192<br><sub>Alphabet books often use the xylophone for the hard letter**[ X]**</sub><br>**helicopter** 0.1101<br><sub>The loud whop-whop sound of a helicopter comes from its**[ wh]**</sub><br>**violin** 0.1039 ◦<br><sub>Two curved openings shaped like the letter**[ f]**</sub> |
| L14 | **tambourine** 0.2573<br><sub>The jingles on a tambourine are called**[ z]**</sub><br>**zebra** 0.2537 ◦<br><sub>On the savanna, a**[ z]**</sub><br>**zebra** 0.2513 ◦<br><sub>When it senses trouble, a**[ z]**</sub> | **tambourine** 0.1230<br><sub>The jingles on a tambourine are called**[ z]**</sub><br>**swan** 0.0840 ◦<br><sub>Black feathers and a red bill make the**[ black]**</sub><br>**basketball** 0.0826<br><sub>On city playgrounds, friends shoot basketball at outdoor hoops until dark**[.]**</sub> |
| L21 | **motorcycle** 0.3566 ◦<br><sub>The rider**[ of]**</sub><br>**sofa** 0.3514 ◦<br><sub>Another name for**[ a]**</sub><br>**penguin** 0.3489 ◦<br><sub>Many kinds of**[ p]**</sub> | **parrot** 0.1126 ◦<br><sub>Two toes point forward and**[ two]**</sub><br>**strawberry** 0.1067 ◦<br><sub>At pick-your**[-]**</sub><br>**banjo** 0.0992<br><sub>A banjo player rolls**[ the]**</sub> |
| L27 | **pinwheel** 0.2353<br><sub>Four curled points meet at a pin in the pinwheel center**[.]**</sub><br>**gorilla** 0.2092 ◦<br><sub>To show**[ strength]**</sub><br>**lamp** 0.2081<br><sub>The glass shade on the lamp glows a warm yellow when it is on**[.]**</sub> | **swimming** 0.1055 ◦<br><sub>Breaststroke, backstroke, butterfly, and freestyle are**[ the]**</sub><br>**pinwheel** 0.1049<br><sub>Four curled points meet at a pin in the pinwheel center**[.]**</sub><br>**ukulele** 0.0940<br><sub>A ukulele is a small, light string instrument with**[ just]**</sub> |

</details>

<details open><summary><b>004</b> <sub>token 72 · position 71 · id 8759</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **robot** 0.2392 ●<br><sub>A playwright first used the word**[ robot]**</sub><br>**violin** 0.2308<br><sub>A violin is small and wooden, with**[ four]**</sub><br>**pinwheel** 0.2256 ◦<br><sub>**[Four]**</sub> | **pinwheel** 0.1349 ◦<br><sub>**[Four]**</sub><br>**chair** 0.1224<br><sub>A chair has**[ four]**</sub><br>**violin** 0.1213<br><sub>A violin is small and wooden, with**[ four]**</sub> |
| L14 | **apple** 0.2327<br><sub>An apple floats in water because a**[ quarter]**</sub><br>**harp** 0.2307<br><sub>A big concert harp has forty**[-seven]**</sub><br>**checkers** 0.2228 ◦<br><sub>Tw**[elve]**</sub> | **chess** 0.1466<br><sub>A chess board has sixty**[-four]**</sub><br>**harp** 0.1401<br><sub>A big concert harp has forty**[-seven]**</sub><br>**chess** 0.1278<br><sub>Each chess player starts with**[ sixteen]**</sub> |
| L21 | **watermelon** 0.2186<br><sub>Tapping a watermelon and hearing a hollow thump tells you**[ it]**</sub><br>**gorilla** 0.1963<br><sub>Deep in the misty mountain forests of central Africa, a gorilla**[ family]**</sub><br>**kangaroo** 0.1930<br><sub>Road signs in Australia warn drivers that a kangaroo**[ may]**</sub> | **watermelon** 0.1590<br><sub>Tapping a watermelon and hearing a hollow thump tells you**[ it]**</sub><br>**kangaroo** 0.1184<br><sub>Road signs in Australia warn drivers that a kangaroo**[ may]**</sub><br>**submarine** 0.1169 ●<br><sub>At the naval base, a**[ submarine]**</sub> |
| L27 | **trumpet** 0.2989<br><sub>Fanfares on a shiny trumpet announce the**[ queen]**</sub><br>**gymnastics** 0.2950<br><sub>At the local gymnastics**[ club]**</sub><br>**zebra** 0.2926 ◦<br><sub>When it senses**[ trouble]**</sub> | **violin** 0.1080<br><sub>Some old violin makers in Italy built instruments**[ that]**</sub><br>**archery** 0.0936 ◦<br><sub>In old legends, heroes in the**[ forest]**</sub><br>**doll** 0.0903<br><sub>Long before plastic, a doll**[ might]**</sub> |

</details>

<details><summary><b>was</b> <sub>token 73 · position 72 · id 574</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **owl** 0.5140<br><sub>In many stories, the owl**[ is]**</sub><br>**lion** 0.5042<br><sub>In many stories, the lion**[ is]**</sub><br>**ostrich** 0.4917<br><sub>Although it is a bird, an ostrich**[ is]**</sub> | **owl** 0.2148<br><sub>In many stories, the owl**[ is]**</sub><br>**ostrich** 0.2034<br><sub>Although it is a bird, an ostrich**[ is]**</sub><br>**lion** 0.1888<br><sub>In many stories, the lion**[ is]**</sub> |
| L14 | **owl** 0.3956<br><sub>In many stories, the owl**[ is]**</sub><br>**piano** 0.3956<br><sub>The piano**[ was]**</sub><br>**lion** 0.3944<br><sub>In many stories, the lion**[ is]**</sub> | **piano** 0.1812<br><sub>The piano**[ was]**</sub><br>**pineapple** 0.1606 ◦<br><sub>Hawaii**[ is]**</sub><br>**duck** 0.1499<br><sub>Water rolls right off a duck because its feathers**[ are]**</sub> |
| L21 | **tiger** 0.3687<br><sub>A tiger**[ is]**</sub><br>**submarine** 0.3686<br><sub>A submarine**[ is]**</sub><br>**lion** 0.3515<br><sub>A lion cub**[ is]**</sub> | **tiger** 0.1934<br><sub>A tiger**[ is]**</sub><br>**submarine** 0.1882<br><sub>A submarine**[ is]**</sub><br>**gorilla** 0.1867<br><sub>The gorilla**[ is]**</sub> |
| L27 | **submarine** 0.3506<br><sub>A submarine**[ is]**</sub><br>**tiger** 0.3368<br><sub>A tiger**[ is]**</sub><br>**scooter** 0.3287<br><sub>A shiny new scooter**[ is]**</sub> | **submarine** 0.1735<br><sub>A submarine**[ is]**</sub><br>**gorilla** 0.1492<br><sub>The gorilla**[ is]**</sub><br>**tiger** 0.1466<br><sub>A tiger**[ is]**</sub> |

</details>

<details><summary><b>on</b> <sub>token 74 · position 73 · id 389</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **camel** 0.4650<br><sub>The camel is**[ at]**</sub><br>**harp** 0.4164<br><sub>In Ireland, a small harp appears**[ on]**</sub><br>**ambulance** 0.3876<br><sub>Inside every ambulance are bandages, oxygen tanks, and a stretcher**[ on]**</sub> | **camel** 0.2767<br><sub>The camel is**[ at]**</sub><br>**surfing** 0.2080 ◦<br><sub>Families**[ on]**</sub><br>**surfing** 0.1876 ◦<br><sub>Families on**[ the]**</sub> |
| L14 | **camel** 0.4544<br><sub>The camel is**[ at]**</sub><br>**surfing** 0.4515 ◦<br><sub>Families**[ on]**</sub><br>**lion** 0.4118<br><sub>Most wild lion families live**[ on]**</sub> | **camel** 0.2966<br><sub>The camel is**[ at]**</sub><br>**surfing** 0.2646 ◦<br><sub>Families**[ on]**</sub><br>**surfing** 0.2034 ◦<br><sub>Families on**[ the]**</sub> |
| L21 | **tiger** 0.4587<br><sub>A tiger moves quietly through the tall grass**[ on]**</sub><br>**ambulance** 0.4458<br><sub>An ambulance has flashing red lights and a loud siren**[ on]**</sub><br>**surfing** 0.4223 ◦<br><sub>Families**[ on]**</sub> | **surfing** 0.3027 ◦<br><sub>Families**[ on]**</sub><br>**tiger** 0.2761<br><sub>A tiger moves quietly through the tall grass**[ on]**</sub><br>**ambulance** 0.2648<br><sub>An ambulance has flashing red lights and a loud siren**[ on]**</sub> |
| L27 | **tiger** 0.4767<br><sub>A tiger moves quietly through the tall grass**[ on]**</sub><br>**surfing** 0.4552 ◦<br><sub>Families**[ on]**</sub><br>**ambulance** 0.4383<br><sub>An ambulance has flashing red lights and a loud siren**[ on]**</sub> | **surfing** 0.2827 ◦<br><sub>Families**[ on]**</sub><br>**tiger** 0.2591<br><sub>A tiger moves quietly through the tall grass**[ on]**</sub><br>**ambulance** 0.2071<br><sub>An ambulance has flashing red lights and a loud siren**[ on]**</sub> |

</details>

<details><summary><b>a</b> <sub>token 75 · position 74 · id 264</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **airplane** 0.5581<br><sub>Travelers buckle their seatbelts before the airplane takes off on**[ a]**</sub><br>**tractor** 0.5403<br><sub>An old farm tractor pulls families along on**[ a]**</sub><br>**motorcycle** 0.4926 ◦<br><sub>Police officers patrol the highway on**[ a]**</sub> | **airplane** 0.2933<br><sub>Travelers buckle their seatbelts before the airplane takes off on**[ a]**</sub><br>**tractor** 0.1849<br><sub>An old farm tractor pulls families along on**[ a]**</sub><br>**tennis** 0.1678<br><sub>The fastest tennis serves fly faster than cars on**[ a]**</sub> |
| L14 | **airplane** 0.4808<br><sub>A large airplane can carry hundreds of passengers on**[ a]**</sub><br>**airplane** 0.4620<br><sub>Travelers buckle their seatbelts before the airplane takes off on**[ a]**</sub><br>**robin** 0.4406<br><sub>Early in the morning, a robin sings**[ a]**</sub> | **airplane** 0.1831<br><sub>Travelers buckle their seatbelts before the airplane takes off on**[ a]**</sub><br>**eagle** 0.1615 ◦<br><sub>High on**[ a]**</sub><br>**violin** 0.1614<br><sub>As the bow glides across its strings, the violin sings**[ a]**</sub> |
| L21 | **airplane** 0.4193<br><sub>A large airplane can carry hundreds of passengers on**[ a]**</sub><br>**airplane** 0.3989<br><sub>Travelers buckle their seatbelts before the airplane takes off on**[ a]**</sub><br>**motorcycle** 0.3982 ◦<br><sub>Police officers patrol the highway on**[ a]**</sub> | **airplane** 0.2096<br><sub>A large airplane can carry hundreds of passengers on**[ a]**</sub><br>**motorcycle** 0.1950 ◦<br><sub>Police officers patrol the highway on**[ a]**</sub><br>**airplane** 0.1704<br><sub>Travelers buckle their seatbelts before the airplane takes off on**[ a]**</sub> |
| L27 | **airplane** 0.3498<br><sub>A large airplane can carry hundreds of passengers on**[ a]**</sub><br>**motorcycle** 0.3337 ◦<br><sub>Police officers patrol the highway on**[ a]**</sub><br>**airplane** 0.3256<br><sub>Travelers buckle their seatbelts before the airplane takes off on**[ a]**</sub> | **motorcycle** 0.1918 ◦<br><sub>Police officers patrol the highway on**[ a]**</sub><br>**airplane** 0.1671<br><sub>A large airplane can carry hundreds of passengers on**[ a]**</sub><br>**ambulance** 0.1477<br><sub>At the fire station, an ambulance waits ready for the**[ next]**</sub> |

</details>

<details><summary><b>mission</b> <sub>token 76 · position 75 · id 9131</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **ukulele** 0.3912<br><sub>A ukulele is light enough to carry in a backpack on any**[ trip]**</sub><br>**bus** 0.3882 ◦<br><sub>On a field**[ trip]**</sub><br>**owl** 0.3536<br><sub>At night, the owl flies silently while**[ hunting]**</sub> | **bus** 0.2026 ◦<br><sub>On a field**[ trip]**</sub><br>**owl** 0.1719<br><sub>At night, the owl flies silently while**[ hunting]**</sub><br>**bus** 0.1697 ◦<br><sub>On a field trip**[,]**</sub> |
| L14 | **bus** 0.4166 ◦<br><sub>On a field**[ trip]**</sub><br>**airplane** 0.4013<br><sub>A large airplane can carry hundreds of passengers on a single**[ trip]**</sub><br>**sofa** 0.3974<br><sub>The family cuddles together on the sofa to watch a**[ movie]**</sub> | **bus** 0.2209 ◦<br><sub>On a field**[ trip]**</sub><br>**ukulele** 0.1796<br><sub>A ukulele is light enough to carry in a backpack on any**[ trip]**</sub><br>**yo-yo** 0.1648<br><sub>Dad dusts off his old yo-yo and shows everyone a**[ trick]**</sub> |
| L21 | **bus** 0.3509 ◦<br><sub>On a field**[ trip]**</sub><br>**submarine** 0.3075<br><sub>At the naval base, a submarine rests at the pier between long voy**[ages]**</sub><br>**airplane** 0.2943<br><sub>A large airplane can carry hundreds of passengers on a single**[ trip]**</sub> | **bus** 0.2519 ◦<br><sub>On a field**[ trip]**</sub><br>**ukulele** 0.1712<br><sub>A ukulele is light enough to carry in a backpack on any**[ trip]**</sub><br>**submarine** 0.1708<br><sub>At the naval base, a submarine rests at the pier between long voy**[ages]**</sub> |
| L27 | **bus** 0.3705 ◦<br><sub>On a field**[ trip]**</sub><br>**submarine** 0.3098<br><sub>At the naval base, a submarine rests at the pier between long voy**[ages]**</sub><br>**drum** 0.3097<br><sub>Long ago, the sound of a drum carried**[ news]**</sub> | **bus** 0.2113 ◦<br><sub>On a field**[ trip]**</sub><br>**submarine** 0.1652<br><sub>At the naval base, a submarine rests at the pier between long voy**[ages]**</sub><br>**ukulele** 0.1482<br><sub>A ukulele is light enough to carry in a backpack on any**[ trip]**</sub> |

</details>

<details><summary><b>to</b> <sub>token 77 · position 76 · id 311</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **piano** 0.4392<br><sub>The piano was named for its power**[ to]**</sub><br>**sandcastle** 0.4039 ◦<br><sub>Brothers and sisters team up**[ to]**</sub><br>**penguin** 0.4000<br><sub>A hungry penguin dives deep into the sea**[ to]**</sub> | **piano** 0.2584<br><sub>The piano was named for its power**[ to]**</sub><br>**sandcastle** 0.2137 ◦<br><sub>Brothers and sisters team up**[ to]**</sub><br>**flamingo** 0.2050 ◦<br><sub>Young dancers try**[ to]**</sub> |
| L14 | **penguin** 0.4758<br><sub>A hungry penguin dives deep into the sea**[ to]**</sub><br>**monkey** 0.4703<br><sub>A clever monkey can use a stick as a tool**[ to]**</sub><br>**tractor** 0.4690 ◦<br><sub>A farmer climbs a ladder**[ to]**</sub> | **sandcastle** 0.2254 ◦<br><sub>Brothers and sisters team up**[ to]**</sub><br>**monkey** 0.2025<br><sub>A clever monkey can use a stick as a tool**[ to]**</sub><br>**tractor** 0.1947 ◦<br><sub>A farmer climbs a ladder**[ to]**</sub> |
| L21 | **sandcastle** 0.4115 ◦<br><sub>Brothers and sisters team up**[ to]**</sub><br>**penguin** 0.3920<br><sub>A hungry penguin dives deep into the sea**[ to]**</sub><br>**flamingo** 0.3736 ◦<br><sub>Young dancers try**[ to]**</sub> | **sandcastle** 0.2757 ◦<br><sub>Brothers and sisters team up**[ to]**</sub><br>**flamingo** 0.2067 ◦<br><sub>Young dancers try**[ to]**</sub><br>**penguin** 0.1829<br><sub>A hungry penguin dives deep into the sea**[ to]**</sub> |
| L27 | **sandcastle** 0.3605 ◦<br><sub>Brothers and sisters team up**[ to]**</sub><br>**penguin** 0.3368<br><sub>A hungry penguin dives deep into the sea**[ to]**</sub><br>**helicopter** 0.3315<br><sub>Firefighters use a helicopter**[ to]**</sub> | **sandcastle** 0.2007 ◦<br><sub>Brothers and sisters team up**[ to]**</sub><br>**helicopter** 0.1356<br><sub>Over busy highways, a news helicopter hovers**[ to]**</sub><br>**helicopter** 0.1325<br><sub>Firefighters use a helicopter**[ to]**</sub> |

</details>

<details><summary><b>infiltr</b> <sub>token 78 · position 77 · id 43364</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **monkey** 0.3306<br><sub>Nimble hands and a curious face help a monkey**[ explore]**</sub><br>**monkey** 0.3190<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub><br>**parrot** 0.3084<br><sub>A parrot uses its beak like a third foot when it**[ climbs]**</sub> | **monkey** 0.1600<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub><br>**lion** 0.1453<br><sub>The sandy golden fur of a lion blends**[ in]**</sub><br>**saxophone** 0.1439 ◦<br><sub>A thin wooden reed**[ vibr]**</sub> |
| L14 | **parrot** 0.3854<br><sub>A parrot uses its beak like a third foot when it**[ climbs]**</sub><br>**monkey** 0.3713<br><sub>Nimble hands and a curious face help a monkey**[ explore]**</sub><br>**rocket** 0.3698<br><sub>Far above the sky, a rocket carries satellites**[ into]**</sub> | **lion** 0.1816<br><sub>The sandy golden fur of a lion blends**[ in]**</sub><br>**submarine** 0.1686<br><sub>A submarine uses sound waves called sonar to find its way**[ underwater]**</sub><br>**submarine** 0.1509<br><sub>From below the surface, the submarine crew peeks out through a per**[is]**</sub> |
| L21 | **monkey** 0.3931<br><sub>Nimble hands and a curious face help a monkey**[ explore]**</sub><br>**submarine** 0.3929<br><sub>A submarine uses sound waves called sonar to find its way**[ underwater]**</sub><br>**basketball** 0.3847 ◦<br><sub>A teacher**[ invented]**</sub> | **saxophone** 0.1986 ◦<br><sub>A thin wooden reed**[ vibr]**</sub><br>**truck** 0.1634<br><sub>A garbage truck lifts the bins and**[ empt]**</sub><br>**lion** 0.1593<br><sub>The sandy golden fur of a lion blends**[ in]**</sub> |
| L27 | **saxophone** 0.3385 ◦<br><sub>A thin wooden reed**[ vibr]**</sub><br>**basketball** 0.3155 ◦<br><sub>In school gyms, sneakers**[ sque]**</sub><br>**banana** 0.3144<br><sub>At the grocery store, a green banana waits a few days to**[ rip]**</sub> | **saxophone** 0.2556 ◦<br><sub>A thin wooden reed**[ vibr]**</sub><br>**basketball** 0.1721 ◦<br><sub>In school gyms, sneakers**[ sque]**</sub><br>**banana** 0.1600<br><sub>At the grocery store, a green banana waits a few days to**[ rip]**</sub> |

</details>

<details><summary><b>ate</b> <sub>token 79 · position 78 · id 349</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **monkey** 0.3892<br><sub>Nimble hands and a curious face help a monkey**[ explore]**</sub><br>**monkey** 0.3554<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub><br>**penguin** 0.3481<br><sub>Short stiff wings help the penguin glide**[ through]**</sub> | **monkey** 0.1810<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub><br>**seesaw** 0.1638<br><sub>Big brothers sometimes hold the seesaw down to**[ tease]**</sub><br>**shelf** 0.1269 ◦<br><sub>Dad needed a ladder to**[ reach]**</sub> |
| L14 | **penguin** 0.4309<br><sub>A hungry penguin dives deep**[ into]**</sub><br>**monkey** 0.4156<br><sub>Nimble hands and a curious face help a monkey**[ explore]**</sub><br>**penguin** 0.4094<br><sub>A hungry penguin dives deep into**[ the]**</sub> | **shelf** 0.1517 ◦<br><sub>Dad needed a ladder to**[ reach]**</sub><br>**truck** 0.1493<br><sub>With a loud beep, the truck backs up slowly**[ into]**</sub><br>**motorcycle** 0.1491 ◦<br><sub>Police officers patrol**[ the]**</sub> |
| L21 | **penguin** 0.3174<br><sub>A hungry penguin dives deep**[ into]**</sub><br>**gymnastics** 0.3139 ◦<br><sub>Soft blue mats cover the floor**[ of]**</sub><br>**helicopter** 0.3054 ◦<br><sub>On the roof**[ of]**</sub> | **piano** 0.1458 ◦<br><sub>Inside**[ a]**</sub><br>**monkey** 0.1431<br><sub>Nimble hands and a curious face help a monkey**[ explore]**</sub><br>**taxi** 0.1380 ◦<br><sub>Inside**[ the]**</sub> |
| L27 | **gymnastics** 0.3292 ◦<br><sub>Soft blue mats cover the floor**[ of]**</sub><br>**helicopter** 0.3280 ◦<br><sub>On the roof**[ of]**</sub><br>**swan** 0.3196 ◦<br><sub>Among the reeds at the edge**[ of]**</sub> | **submarine** 0.1122<br><sub>Deep below the ocean waves, a submarine**[ travels]**</sub><br>**submarine** 0.1109 ◦<br><sub>At the naval base**[,]**</sub><br>**gymnastics** 0.1098 ◦<br><sub>Soft blue mats cover the floor**[ of]**</sub> |

</details>

<details><summary><b>the</b> <sub>token 80 · position 79 · id 279</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **penguin** 0.6427<br><sub>A hungry penguin dives deep into**[ the]**</sub><br>**shelf** 0.6307 ◦<br><sub>Dad needed a ladder to reach**[ the]**</sub><br>**ambulance** 0.6229 ◦<br><sub>During school visits, paramedics let kids peek inside**[ the]**</sub> | **shelf** 0.2484 ◦<br><sub>Dad needed a ladder to reach**[ the]**</sub><br>**ambulance** 0.2301 ◦<br><sub>During school visits, paramedics let kids peek inside**[ the]**</sub><br>**shelf** 0.2195<br><sub>Dad needed a ladder to reach the top shelf of**[ the]**</sub> |
| L14 | **penguin** 0.6078<br><sub>A hungry penguin dives deep into**[ the]**</sub><br>**tiger** 0.6000<br><sub>A tiger moves quietly through**[ the]**</sub><br>**eagle** 0.5905<br><sub>Bird watchers use binoculars to follow an eagle circling over**[ the]**</sub> | **submarine** 0.1599<br><sub>Deep below the ocean waves, a submarine travels quietly through**[ the]**</sub><br>**canoe** 0.1580<br><sub>With gentle strokes, the canoe slips silently across**[ the]**</sub><br>**giraffe** 0.1579<br><sub>A hungry giraffe stretches up to pull leaves from**[ the]**</sub> |
| L21 | **helicopter** 0.4042 ◦<br><sub>On the roof of**[ the]**</sub><br>**penguin** 0.4042 ◦<br><sub>Like a tiny waiter in**[ a]**</sub><br>**trampoline** 0.4006 ◦<br><sub>A tall safety net circles**[ the]**</sub> | **penguin** 0.1778 ◦<br><sub>Like a tiny waiter in**[ a]**</sub><br>**saxophone** 0.1767<br><sub>On late-night city streets, a saxophone solo drifts from**[ an]**</sub><br>**taxi** 0.1748 ◦<br><sub>Inside**[ the]**</sub> |
| L27 | **helicopter** 0.3260 ◦<br><sub>On the roof of**[ the]**</sub><br>**taxi** 0.3218 ◦<br><sub>Inside**[ the]**</sub><br>**bus** 0.3218 ◦<br><sub>Inside**[ the]**</sub> | **taxi** 0.1639 ◦<br><sub>Inside**[ the]**</sub><br>**bus** 0.1639 ◦<br><sub>Inside**[ the]**</sub><br>**piano** 0.1616 ◦<br><sub>Inside**[ a]**</sub> |

</details>

<details><summary><b>heavily</b> <sub>token 81 · position 80 · id 17345</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **rhino** 0.4757 ◦<br><sub>The**[ heavy]**</sub><br>**motorcycle** 0.4373 ◦<br><sub>In**[ heavy]**</sub><br>**accordion** 0.4327 ◦<br><sub>Straps hold the**[ heavy]**</sub> | **rhino** 0.2777 ◦<br><sub>The**[ heavy]**</sub><br>**motorcycle** 0.2279 ◦<br><sub>In**[ heavy]**</sub><br>**taxi** 0.1982 ◦<br><sub>Travelers with**[ heavy]**</sub> |
| L14 | **rhino** 0.4469 ◦<br><sub>The**[ heavy]**</sub><br>**motorcycle** 0.4448 ◦<br><sub>In**[ heavy]**</sub><br>**taxi** 0.4291 ◦<br><sub>Travelers with**[ heavy]**</sub> | **rhino** 0.2892 ◦<br><sub>The**[ heavy]**</sub><br>**motorcycle** 0.2651 ◦<br><sub>In**[ heavy]**</sub><br>**truck** 0.2404 ◦<br><sub>A**[ heavy]**</sub> |
| L21 | **motorcycle** 0.3607 ◦<br><sub>In**[ heavy]**</sub><br>**rhino** 0.3569 ◦<br><sub>The**[ heavy]**</sub><br>**truck** 0.3399 ◦<br><sub>A**[ heavy]**</sub> | **rhino** 0.3020 ◦<br><sub>The**[ heavy]**</sub><br>**motorcycle** 0.2931 ◦<br><sub>In**[ heavy]**</sub><br>**truck** 0.2794 ◦<br><sub>A**[ heavy]**</sub> |
| L27 | **rhino** 0.3254 ◦<br><sub>The**[ heavy]**</sub><br>**motorcycle** 0.3188 ◦<br><sub>In**[ heavy]**</sub><br>**truck** 0.3114 ◦<br><sub>A**[ heavy]**</sub> | **rhino** 0.2030 ◦<br><sub>The**[ heavy]**</sub><br>**motorcycle** 0.1857 ◦<br><sub>In**[ heavy]**</sub><br>**truck** 0.1807 ◦<br><sub>A**[ heavy]**</sub> |

</details>

<details><summary><b>guarded</b> <sub>token 82 · position 81 · id 64263</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **ostrich** 0.3632<br><sub>On some farms, an ostrich wanders a large**[ fenced]**</sub><br>**violin** 0.3463 ◦<br><sub>On a**[ busy]**</sub><br>**kangaroo** 0.3424<br><sub>When resting, the kangaroo leans back and balances on its**[ sturdy]**</sub> | **ostrich** 0.1890<br><sub>On some farms, an ostrich wanders a large**[ fenced]**</sub><br>**tennis** 0.1727<br><sub>At the park, two public tennis courts sit behind a tall**[ fence]**</sub><br>**motorcycle** 0.1444 ◦<br><sub>Police officers**[ patrol]**</sub> |
| L14 | **ostrich** 0.4421<br><sub>On some farms, an ostrich wanders a large**[ fenced]**</sub><br>**eagle** 0.4030<br><sub>Bird watchers use binoculars to follow an eagle circling over**[ the]**</sub><br>**motorcycle** 0.3975 ◦<br><sub>Police officers patrol**[ the]**</sub> | **ostrich** 0.1526<br><sub>On some farms, an ostrich wanders a large**[ fenced]**</sub><br>**parrot** 0.1291<br><sub>With its strong beak, the parrot cracks open**[ hard]**</sub><br>**whistle** 0.1285 ◦<br><sub>Crossing**[ guards]**</sub> |
| L21 | **trampoline** 0.3644 ◦<br><sub>A tall safety net circles**[ the]**</sub><br>**helicopter** 0.3567 ◦<br><sub>On the roof of**[ the]**</sub><br>**van** 0.3557 ◦<br><sub>The sliding door of**[ the]**</sub> | **piano** 0.1746 ◦<br><sub>Inside a**[ grand]**</sub><br>**van** 0.1719 ◦<br><sub>The sliding door of**[ the]**</sub><br>**helicopter** 0.1573 ◦<br><sub>On the roof of**[ the]**</sub> |
| L27 | **helicopter** 0.2934 ◦<br><sub>On the roof of**[ the]**</sub><br>**piano** 0.2921 ◦<br><sub>Inside a**[ grand]**</sub><br>**trampoline** 0.2858 ◦<br><sub>A tall safety net circles**[ the]**</sub> | **helicopter** 0.1790 ◦<br><sub>On the roof of**[ the]**</sub><br>**van** 0.1763 ◦<br><sub>The sliding door of**[ the]**</sub><br>**piano** 0.1663 ◦<br><sub>Inside a**[ grand]**</sub> |

</details>

<details><summary><b>facility</b> <sub>token 83 · position 82 · id 12764</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **helicopter** 0.5479 ◦<br><sub>On the roof of the**[ hospital]**</sub><br>**submarine** 0.5067 ◦<br><sub>At the naval**[ base]**</sub><br>**ostrich** 0.4992 ◦<br><sub>Visitors to the**[ farm]**</sub> | **submarine** 0.2374 ◦<br><sub>At the naval**[ base]**</sub><br>**truck** 0.1917 ◦<br><sub>Near the**[ building]**</sub><br>**ambulance** 0.1876<br><sub>Outside the emergency room, an ambulance parks beside the wide**[ hospital]**</sub> |
| L14 | **eagle** 0.5035<br><sub>Bird watchers use binoculars to follow an eagle circling over the**[ valley]**</sub><br>**ostrich** 0.4984<br><sub>On some farms, an ostrich wanders a large fenced**[ field]**</sub><br>**helicopter** 0.4951 ◦<br><sub>On the roof of the**[ hospital]**</sub> | **submarine** 0.2060 ◦<br><sub>At the naval**[ base]**</sub><br>**eagle** 0.1957<br><sub>Bird watchers use binoculars to follow an eagle circling over the**[ valley]**</sub><br>**truck** 0.1844 ◦<br><sub>Near the**[ building]**</sub> |
| L21 | **ostrich** 0.3873<br><sub>On some farms, an ostrich wanders a large fenced**[ field]**</sub><br>**tractor** 0.3823<br><sub>Slow but mighty, the tractor drags stumps and rocks out of new farm**[ fields]**</sub><br>**owl** 0.3813<br><sub>At night, the owl flies silently while hunting for mice in the**[ fields]**</sub> | **crayon** 0.2058 ◦<br><sub>Fact**[ories]**</sub><br>**submarine** 0.1618 ◦<br><sub>At the naval**[ base]**</sub><br>**tennis** 0.1617<br><sub>At the park, two public tennis courts sit behind a tall**[ fence]**</sub> |
| L27 | **panda** 0.3859<br><sub>High in the misty mountains of China, a panda roams cool bamboo**[ forests]**</sub><br>**owl** 0.3843<br><sub>At night, the owl flies silently while hunting for mice in the**[ fields]**</sub><br>**tennis** 0.3763<br><sub>At the park, two public tennis courts sit behind a tall**[ fence]**</sub> | **crayon** 0.1800 ◦<br><sub>Fact**[ories]**</sub><br>**owl** 0.1706<br><sub>At night, the owl flies silently while hunting for mice in the**[ fields]**</sub><br>**submarine** 0.1602 ◦<br><sub>At the naval**[ base]**</sub> |

</details>

<details><summary><b>.</b> <sub>token 84 · position 83 · id 13</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **zebra** 0.5022<br><sub>All day long the zebra nibbles grass and keeps an eye out for danger**[.]**</sub><br>**ostrich** 0.4890<br><sub>With long powerful legs, the ostrich can run faster than any other bird**[.]**</sub><br>**koala** 0.4863<br><sub>Sharp curved claws help the koala grip tree trunks as it climbs**[.]**</sub> | **zebra** 0.1353<br><sub>All day long the zebra nibbles grass and keeps an eye out for danger**[.]**</sub><br>**giraffe** 0.1311<br><sub>With its very long neck and brown patches, the giraffe stands out easily**[.]**</sub><br>**shelf** 0.1310<br><sub>Dad needed a ladder to reach the top shelf of the closet**[.]**</sub> |
| L14 | **tiger** 0.4803<br><sub>A tiger moves quietly through the tall grass on soft padded feet**[.]**</sub><br>**rocket** 0.4781<br><sub>With a mighty roar, the rocket blasts off and climbs toward space**[.]**</sub><br>**submarine** 0.4746<br><sub>Deep below the ocean waves, a submarine travels quietly through the dark**[.]**</sub> | **owl** 0.1342<br><sub>At night, the owl flies silently while hunting for mice in the fields**[.]**</sub><br>**tiger** 0.1165<br><sub>A tiger moves quietly through the tall grass on soft padded feet**[.]**</sub><br>**table** 0.1140<br><sub>The round wooden table in the kitchen has a smooth, polished surface**[.]**</sub> |
| L21 | **submarine** 0.4948<br><sub>Deep below the ocean waves, a submarine travels quietly through the dark**[.]**</sub><br>**tiger** 0.4561<br><sub>A tiger moves quietly through the tall grass on soft padded feet**[.]**</sub><br>**submarine** 0.4549<br><sub>From below the surface, the submarine crew peeks out through a periscope**[.]**</sub> | **submarine** 0.2370<br><sub>Deep below the ocean waves, a submarine travels quietly through the dark**[.]**</sub><br>**owl** 0.1777<br><sub>Deep in the forest, an owl rests in a hollow tree during the day**[.]**</sub><br>**giraffe** 0.1716<br><sub>In the wild, a giraffe wanders the dry plains and open woodlands of Africa**[.]**</sub> |
| L27 | **submarine** 0.3735<br><sub>Deep below the ocean waves, a submarine travels quietly through the dark**[.]**</sub><br>**submarine** 0.3709<br><sub>From below the surface, the submarine crew peeks out through a periscope**[.]**</sub><br>**helicopter** 0.3344<br><sub>Over busy highways, a news helicopter hovers to report on traffic below**[.]**</sub> | **submarine** 0.2058<br><sub>Deep below the ocean waves, a submarine travels quietly through the dark**[.]**</sub><br>**submarine** 0.1973<br><sub>From below the surface, the submarine crew peeks out through a periscope**[.]**</sub><br>**tiger** 0.1652<br><sub>A tiger moves quietly through the tall grass on soft padded feet**[.]**</sub> |

</details>

<details><summary><b>With</b> <sub>token 85 · position 84 · id 3161</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **ostrich** 0.6130 ◦<br><sub>**[With]**</sub><br>**elephant** 0.6130 ◦<br><sub>**[With]**</sub><br>**giraffe** 0.6130 ◦<br><sub>**[With]**</sub> | **ostrich** 0.4933 ◦<br><sub>**[With]**</sub><br>**elephant** 0.4933 ◦<br><sub>**[With]**</sub><br>**giraffe** 0.4933 ◦<br><sub>**[With]**</sub> |
| L14 | **ostrich** 0.5057 ◦<br><sub>**[With]**</sub><br>**giraffe** 0.5057 ◦<br><sub>**[With]**</sub><br>**elephant** 0.5057 ◦<br><sub>**[With]**</sub> | **ostrich** 0.4217 ◦<br><sub>**[With]**</sub><br>**elephant** 0.4217 ◦<br><sub>**[With]**</sub><br>**giraffe** 0.4217 ◦<br><sub>**[With]**</sub> |
| L21 | **ostrich** 0.4352 ◦<br><sub>**[With]**</sub><br>**giraffe** 0.4352 ◦<br><sub>**[With]**</sub><br>**elephant** 0.4352 ◦<br><sub>**[With]**</sub> | **ostrich** 0.3388 ◦<br><sub>**[With]**</sub><br>**giraffe** 0.3388 ◦<br><sub>**[With]**</sub><br>**elephant** 0.3388 ◦<br><sub>**[With]**</sub> |
| L27 | **eagle** 0.3796<br><sub>Diving fast, the eagle snatches a fish from the river**[ with]**</sub><br>**penguin** 0.3771<br><sub>Cartoons often show the penguin sliding down snowy hills**[ with]**</sub><br>**giraffe** 0.3755 ◦<br><sub>**[With]**</sub> | **ostrich** 0.2808 ◦<br><sub>**[With]**</sub><br>**elephant** 0.2808 ◦<br><sub>**[With]**</sub><br>**giraffe** 0.2808 ◦<br><sub>**[With]**</sub> |

</details>

<details><summary><b>her</b> <sub>token 86 · position 85 · id 1077</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **canoe** 0.5441 ◦<br><sub>Families spot**[ her]**</sub><br>**flute** 0.5340 ◦<br><sub>On quiet mountain hillsides,**[ she]**</sub><br>**giraffe** 0.4697 ◦<br><sub>With**[ its]**</sub> | **flute** 0.4245 ◦<br><sub>On quiet mountain hillsides,**[ she]**</sub><br>**canoe** 0.4212 ◦<br><sub>Families spot**[ her]**</sub><br>**doll** 0.3207<br><sub>On sleepovers, a friend often brings a favorite doll in**[ her]**</sub> |
| L14 | **penguin** 0.4986<br><sub>Cartoons often show the penguin sliding down snowy hills with**[ its]**</sub><br>**eagle** 0.4969<br><sub>Diving fast, the eagle snatches a fish from the river with**[ its]**</sub><br>**swan** 0.4760<br><sub>Snowy white feathers cover the swan, and**[ its]**</sub> | **doll** 0.2872<br><sub>On sleepovers, a friend often brings a favorite doll in**[ her]**</sub><br>**canoe** 0.2771 ◦<br><sub>Families spot**[ her]**</sub><br>**golf** 0.2507<br><sub>Grandpa rides a little cart around the golf course with**[ his]**</sub> |
| L21 | **archery** 0.4507 ◦<br><sub>In old legends, heroes in the forest are famous for**[ their]**</sub><br>**elephant** 0.4382 ◦<br><sub>With**[ its]**</sub><br>**giraffe** 0.4382 ◦<br><sub>With**[ its]**</sub> | **parrot** 0.2421 ◦<br><sub>With**[ its]**</sub><br>**elephant** 0.2421 ◦<br><sub>With**[ its]**</sub><br>**giraffe** 0.2421 ◦<br><sub>With**[ its]**</sub> |
| L27 | **parrot** 0.3551 ◦<br><sub>With**[ its]**</sub><br>**giraffe** 0.3551 ◦<br><sub>With**[ its]**</sub><br>**elephant** 0.3551 ◦<br><sub>With**[ its]**</sub> | **parrot** 0.1977 ◦<br><sub>With**[ its]**</sub><br>**elephant** 0.1977 ◦<br><sub>With**[ its]**</sub><br>**giraffe** 0.1977 ◦<br><sub>With**[ its]**</sub> |

</details>

<details><summary><b>skills</b> <sub>token 87 · position 86 · id 7512</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **karate** 0.5736<br><sub>Kids earn a new karate belt after showing their**[ skills]**</sub><br>**archery** 0.5623<br><sub>In old legends, heroes in the forest are famous for their archery**[ skill]**</sub><br>**piano** 0.3484<br><sub>The piano was named for its**[ power]**</sub> | **archery** 0.4181<br><sub>In old legends, heroes in the forest are famous for their archery**[ skill]**</sub><br>**karate** 0.4056<br><sub>Kids earn a new karate belt after showing their**[ skills]**</sub><br>**gymnastics** 0.1687<br><sub>Judges give each gymnastics routine a score for**[ skill]**</sub> |
| L14 | **karate** 0.5811<br><sub>Kids earn a new karate belt after showing their**[ skills]**</sub><br>**archery** 0.5188<br><sub>In old legends, heroes in the forest are famous for their archery**[ skill]**</sub><br>**yo-yo** 0.3984<br><sub>At contests in Japan, the best yo-yo players perform amazing**[ tricks]**</sub> | **karate** 0.4033<br><sub>Kids earn a new karate belt after showing their**[ skills]**</sub><br>**archery** 0.3171<br><sub>In old legends, heroes in the forest are famous for their archery**[ skill]**</sub><br>**yo-yo** 0.1657<br><sub>At contests in Japan, the best yo-yo players perform amazing**[ tricks]**</sub> |
| L21 | **archery** 0.5212<br><sub>In old legends, heroes in the forest are famous for their archery**[ skill]**</sub><br>**karate** 0.5110<br><sub>Kids earn a new karate belt after showing their**[ skills]**</sub><br>**gymnastics** 0.3719<br><sub>Judges give each gymnastics routine a score for**[ skill]**</sub> | **archery** 0.4499<br><sub>In old legends, heroes in the forest are famous for their archery**[ skill]**</sub><br>**karate** 0.4225<br><sub>Kids earn a new karate belt after showing their**[ skills]**</sub><br>**gymnastics** 0.2423<br><sub>Judges give each gymnastics routine a score for**[ skill]**</sub> |
| L27 | **archery** 0.4449<br><sub>In old legends, heroes in the forest are famous for their archery**[ skill]**</sub><br>**karate** 0.4187<br><sub>Kids earn a new karate belt after showing their**[ skills]**</sub><br>**canoe** 0.3712 ◦<br><sub>With gentle**[ strokes]**</sub> | **archery** 0.3856<br><sub>In old legends, heroes in the forest are famous for their archery**[ skill]**</sub><br>**karate** 0.3260<br><sub>Kids earn a new karate belt after showing their**[ skills]**</sub><br>**gymnastics** 0.1788<br><sub>Judges give each gymnastics routine a score for**[ skill]**</sub> |

</details>

<details><summary><b>hon</b> <sub>token 88 · position 87 · id 5954</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **submarine** 0.4405<br><sub>Museum visitors can climb inside a real submarine and see its narrow**[ b]**</sub><br>**doll** 0.4403<br><sub>Long before plastic, a doll might be carved from wood or sewn from**[ r]**</sub><br>**camel** 0.4258<br><sub>In old picture books, a camel often carries traders across golden**[ d]**</sub> | **doll** 0.2723<br><sub>Long before plastic, a doll might be carved from wood or sewn from**[ r]**</sub><br>**zebra** 0.2593<br><sub>All day long the zebra nibbles grass and keeps**[ an]**</sub><br>**flamingo** 0.2453<br><sub>Large flocks of flamingo birds gather around warm, salty lakes and**[ l]**</sub> |
| L14 | **motorcycle** 0.5038<br><sub>Parades often start with a row of motorcycle riders**[ hon]**</sub><br>**truck** 0.4997<br><sub>Drivers of a long-haul truck often**[ hon]**</sub><br>**eagle** 0.4263<br><sub>Diving fast, the eagle**[ sn]**</sub> | **motorcycle** 0.3375<br><sub>Parades often start with a row of motorcycle riders**[ hon]**</sub><br>**truck** 0.3258<br><sub>Drivers of a long-haul truck often**[ hon]**</sub><br>**eagle** 0.2371<br><sub>Diving fast, the eagle**[ sn]**</sub> |
| L21 | **truck** 0.7283<br><sub>Drivers of a long-haul truck often**[ hon]**</sub><br>**motorcycle** 0.7039<br><sub>Parades often start with a row of motorcycle riders**[ hon]**</sub><br>**helicopter** 0.2957<br><sub>Over busy highways, a news helicopter**[ h]**</sub> | **truck** 0.7173<br><sub>Drivers of a long-haul truck often**[ hon]**</sub><br>**motorcycle** 0.6861<br><sub>Parades often start with a row of motorcycle riders**[ hon]**</sub><br>**rhino** 0.2029 ◦<br><sub>The**[ horn]**</sub> |
| L27 | **truck** 0.6447<br><sub>Drivers of a long-haul truck often**[ hon]**</sub><br>**motorcycle** 0.6214<br><sub>Parades often start with a row of motorcycle riders**[ hon]**</sub><br>**rhino** 0.2525<br><sub>Most of the day, the rhino**[ graz]**</sub> | **truck** 0.5943<br><sub>Drivers of a long-haul truck often**[ hon]**</sub><br>**motorcycle** 0.5723<br><sub>Parades often start with a row of motorcycle riders**[ hon]**</sub><br>**owl** 0.1489<br><sub>Deep in the forest, an owl rests in a**[ hollow]**</sub> |

</details>

<details><summary><b>ed</b> <sub>token 89 · position 88 · id 291</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **apple** 0.3475 ◦<br><sub>Students once gave their teacher a**[ polished]**</sub><br>**karate** 0.3455<br><sub>Kids earn a new karate belt after showing their**[ skills]**</sub><br>**archery** 0.3398<br><sub>In old legends, heroes in the forest are famous for their archery**[ skill]**</sub> | **karate** 0.1948<br><sub>Kids earn a new karate belt after showing their**[ skills]**</sub><br>**apple** 0.1909 ◦<br><sub>Students once gave their teacher a**[ polished]**</sub><br>**archery** 0.1846<br><sub>In old legends, heroes in the forest are famous for their archery**[ skill]**</sub> |
| L14 | **karate** 0.3463<br><sub>Kids earn a new karate belt after showing their**[ skills]**</sub><br>**elephant** 0.3320<br><sub>The thick gray skin of an elephant is wrink**[led]**</sub><br>**archery** 0.3225<br><sub>In old legends, heroes in the forest are famous for their archery**[ skill]**</sub> | **violin** 0.2016 ◦<br><sub>Two curved openings**[ shaped]**</sub><br>**chess** 0.1928<br><sub>In quiet parks, old friends play chess on boards**[ painted]**</sub><br>**swan** 0.1816<br><sub>Snowy white feathers cover the swan, and its long neck**[ bends]**</sub> |
| L21 | **karate** 0.3386<br><sub>Kids earn a new karate belt after showing their**[ skills]**</sub><br>**elephant** 0.3327<br><sub>The thick gray skin of an elephant is wrink**[led]**</sub><br>**flute** 0.3176<br><sub>One of the oldest instruments ever found is a flute**[ carved]**</sub> | **karate** 0.1911<br><sub>Kids earn a new karate belt after showing their**[ skills]**</sub><br>**guitar** 0.1811<br><sub>Kids strum a pretend guitar**[ made]**</sub><br>**chess** 0.1759<br><sub>In quiet parks, old friends play chess on boards**[ painted]**</sub> |
| L27 | **flute** 0.4029<br><sub>One of the oldest instruments ever found is a flute**[ carved]**</sub><br>**sandcastle** 0.4017 ◦<br><sub>Brothers and sisters team**[ up]**</sub><br>**volleyball** 0.4004<br><sub>A volleyball is light and soft with curved panels**[ stitched]**</sub> | **karate** 0.1653<br><sub>Kids earn a new karate belt after showing their**[ skills]**</sub><br>**archery** 0.1553<br><sub>In old legends, heroes in the forest are famous for their archery**[ skill]**</sub><br>**hockey** 0.1392<br><sub>A hockey puck is**[ frozen]**</sub> |

</details>

<details><summary><b>from</b> <sub>token 90 · position 89 · id 505</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **guitar** 0.4298<br><sub>Kids strum a pretend guitar made**[ from]**</sub><br>**peach** 0.4133<br><sub>At the summer market, every ripe peach smells sweet**[ from]**</sub><br>**skating** 0.4127<br><sub>The earliest skating blades were carved**[ from]**</sub> | **peach** 0.2798<br><sub>At the summer market, every ripe peach smells sweet**[ from]**</sub><br>**guitar** 0.2369<br><sub>Kids strum a pretend guitar made**[ from]**</sub><br>**banjo** 0.2349<br><sub>The banjo grew**[ from]**</sub> |
| L14 | **yo-yo** 0.4436<br><sub>Dad dusts off his old yo-yo and shows everyone a trick**[ from]**</sub><br>**chair** 0.4128 ◦<br><sub>Grandpa reads stories aloud**[ from]**</sub><br>**peach** 0.4103<br><sub>At the summer market, every ripe peach smells sweet**[ from]**</sub> | **yo-yo** 0.2853<br><sub>Dad dusts off his old yo-yo and shows everyone a trick**[ from]**</sub><br>**peach** 0.2489<br><sub>At the summer market, every ripe peach smells sweet**[ from]**</sub><br>**parrot** 0.2035<br><sub>At the pet shop, a talking parrot greets customers**[ from]**</sub> |
| L21 | **yo-yo** 0.3980<br><sub>Dad dusts off his old yo-yo and shows everyone a trick**[ from]**</sub><br>**karate** 0.3462<br><sub>A black belt in karate takes many years**[ of]**</sub><br>**peach** 0.3410<br><sub>At the summer market, every ripe peach smells sweet**[ from]**</sub> | **yo-yo** 0.2653<br><sub>Dad dusts off his old yo-yo and shows everyone a trick**[ from]**</sub><br>**peach** 0.2392<br><sub>At the summer market, every ripe peach smells sweet**[ from]**</sub><br>**pinwheel** 0.2130 ◦<br><sub>A breeze**[ from]**</sub> |
| L27 | **yo-yo** 0.3208<br><sub>Dad dusts off his old yo-yo and shows everyone a trick**[ from]**</sub><br>**karate** 0.3114<br><sub>A black belt in karate takes many years**[ of]**</sub><br>**skiing** 0.2708 ◦<br><sub>**[After]**</sub> | **yo-yo** 0.1864<br><sub>Dad dusts off his old yo-yo and shows everyone a trick**[ from]**</sub><br>**karate** 0.1785<br><sub>A black belt in karate takes many years**[ of]**</sub><br>**skiing** 0.1662 ◦<br><sub>**[After]**</sub> |

</details>

<details><summary><b>years</b> <sub>token 91 · position 90 · id 1667</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **elephant** 0.5370<br><sub>People say an elephant never forgets, because it remembers friends for**[ years]**</sub><br>**karate** 0.5360<br><sub>A black belt in karate takes many**[ years]**</sub><br>**pineapple** 0.4890<br><sub>Hawaii is famous for fields where the pineapple has grown for many**[ years]**</sub> | **karate** 0.3806<br><sub>A black belt in karate takes many**[ years]**</sub><br>**elephant** 0.3541<br><sub>People say an elephant never forgets, because it remembers friends for**[ years]**</sub><br>**pineapple** 0.3185<br><sub>Hawaii is famous for fields where the pineapple has grown for many**[ years]**</sub> |
| L14 | **karate** 0.5471<br><sub>A black belt in karate takes many**[ years]**</sub><br>**elephant** 0.5134<br><sub>People say an elephant never forgets, because it remembers friends for**[ years]**</sub><br>**swan** 0.4839<br><sub>Pairs of swan parents often stay together for many**[ years]**</sub> | **elephant** 0.3855<br><sub>People say an elephant never forgets, because it remembers friends for**[ years]**</sub><br>**karate** 0.3841<br><sub>A black belt in karate takes many**[ years]**</sub><br>**swan** 0.3154<br><sub>Pairs of swan parents often stay together for many**[ years]**</sub> |
| L21 | **karate** 0.4808<br><sub>A black belt in karate takes many**[ years]**</sub><br>**elephant** 0.4498<br><sub>People say an elephant never forgets, because it remembers friends for**[ years]**</sub><br>**carrot** 0.4226 ◦<br><sub>Hundreds of**[ years]**</sub> | **karate** 0.3866<br><sub>A black belt in karate takes many**[ years]**</sub><br>**elephant** 0.3793<br><sub>People say an elephant never forgets, because it remembers friends for**[ years]**</sub><br>**carrot** 0.3314 ◦<br><sub>Hundreds of**[ years]**</sub> |
| L27 | **karate** 0.5167<br><sub>A black belt in karate takes many**[ years]**</sub><br>**carrot** 0.4570 ◦<br><sub>Hundreds of**[ years]**</sub><br>**pineapple** 0.4425 ◦<br><sub>It takes about two**[ years]**</sub> | **karate** 0.3588<br><sub>A black belt in karate takes many**[ years]**</sub><br>**carrot** 0.2960 ◦<br><sub>Hundreds of**[ years]**</sub><br>**skiing** 0.2662 ◦<br><sub>After a**[ day]**</sub> |

</details>

<details><summary><b>of</b> <sub>token 92 · position 91 · id 315</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **karate** 0.5700<br><sub>A black belt in karate takes many years**[ of]**</sub><br>**skiing** 0.4618 ◦<br><sub>After a day**[ of]**</sub><br>**shelf** 0.3856<br><sub>In the library, every shelf is packed with rows**[ of]**</sub> | **karate** 0.4465<br><sub>A black belt in karate takes many years**[ of]**</sub><br>**skiing** 0.3277 ◦<br><sub>After a day**[ of]**</sub><br>**karate** 0.2228<br><sub>A black belt in karate takes many years of**[ hard]**</sub> |
| L14 | **karate** 0.5459<br><sub>A black belt in karate takes many years**[ of]**</sub><br>**skiing** 0.4884 ◦<br><sub>After a day**[ of]**</sub><br>**archery** 0.4369 ◦<br><sub>In old legends, heroes in the forest are famous for**[ their]**</sub> | **karate** 0.3332<br><sub>A black belt in karate takes many years**[ of]**</sub><br>**skiing** 0.3069 ◦<br><sub>After a day**[ of]**</sub><br>**submarine** 0.1644<br><sub>A tiny research submarine can carry scientists to the deepest parts**[ of]**</sub> |
| L21 | **karate** 0.4983<br><sub>A black belt in karate takes many years**[ of]**</sub><br>**skiing** 0.4125 ◦<br><sub>After a day**[ of]**</sub><br>**archery** 0.3722 ◦<br><sub>In old legends, heroes in the forest are famous for**[ their]**</sub> | **karate** 0.3035<br><sub>A black belt in karate takes many years**[ of]**</sub><br>**skiing** 0.2498 ◦<br><sub>After a day**[ of]**</sub><br>**archery** 0.1442 ◦<br><sub>In old legends, heroes in the forest are famous for**[ their]**</sub> |
| L27 | **karate** 0.4143<br><sub>A black belt in karate takes many years**[ of]**</sub><br>**skiing** 0.3254 ◦<br><sub>After a day**[ of]**</sub><br>**karate** 0.2992<br><sub>A black belt in karate takes many years of**[ hard]**</sub> | **karate** 0.2869<br><sub>A black belt in karate takes many years**[ of]**</sub><br>**skiing** 0.1955 ◦<br><sub>After a day**[ of]**</sub><br>**karate** 0.1502<br><sub>A black belt in karate takes many years of**[ hard]**</sub> |

</details>

<details><summary><b>training</b> <sub>token 93 · position 92 · id 4967</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **karate** 0.4297<br><sub>A black belt in karate takes many years of hard**[ work]**</sub><br>**karate** 0.3964<br><sub>Kids earn a new karate belt after showing their**[ skills]**</sub><br>**karate** 0.3828<br><sub>Strong kicks, quick blocks, and loud shouts are part of karate**[ practice]**</sub> | **karate** 0.2721<br><sub>A black belt in karate takes many years of hard**[ work]**</sub><br>**karate** 0.2470<br><sub>A black belt in karate takes many years of**[ hard]**</sub><br>**karate** 0.1941<br><sub>A black belt in karate takes many years**[ of]**</sub> |
| L14 | **karate** 0.4248<br><sub>A black belt in karate takes many years of hard**[ work]**</sub><br>**karate** 0.3874<br><sub>Strong kicks, quick blocks, and loud shouts are part of karate**[ practice]**</sub><br>**archery** 0.3814<br><sub>In old legends, heroes in the forest are famous for their archery**[ skill]**</sub> | **karate** 0.1675<br><sub>A black belt in karate takes many years of hard**[ work]**</sub><br>**bicycle** 0.1586 ◦<br><sub>**[Learning]**</sub><br>**swimming** 0.1586 ◦<br><sub>**[Learning]**</sub> |
| L21 | **karate** 0.3833<br><sub>Strong kicks, quick blocks, and loud shouts are part of karate**[ practice]**</sub><br>**karate** 0.3659<br><sub>A black belt in karate takes many years of hard**[ work]**</sub><br>**hockey** 0.3562<br><sub>Little players wobble on the ice at their very first hockey**[ practice]**</sub> | **karate** 0.1517<br><sub>A black belt in karate takes many years of hard**[ work]**</sub><br>**train** 0.1503 ●<br><sub>A long**[ train]**</sub><br>**karate** 0.1443<br><sub>Strong kicks, quick blocks, and loud shouts are part of karate**[ practice]**</sub> |
| L27 | **karate** 0.4545<br><sub>A black belt in karate takes many years of hard**[ work]**</sub><br>**harp** 0.4485<br><sub>People have played the harp for thousands of**[ years]**</sub><br>**gymnastics** 0.4459<br><sub>At the local gymnastics**[ club]**</sub> | **zebra** 0.1647 ◦<br><sub>When it senses**[ trouble]**</sub><br>**koala** 0.1641<br><sub>Each young koala, called a jo**[ey]**</sub><br>**karate** 0.1437<br><sub>A black belt in karate takes many years of hard**[ work]**</sub> |

</details>

<details><summary><b>,</b> <sub>token 94 · position 93 · id 11</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **ostrich** 0.5201 ◦<br><sub>With long powerful legs**[,]**</sub><br>**parrot** 0.4979 ◦<br><sub>With its strong beak**[,]**</sub><br>**giraffe** 0.4677 ◦<br><sub>With its very long neck and brown patches**[,]**</sub> | **ostrich** 0.2999 ◦<br><sub>With long powerful legs**[,]**</sub><br>**giraffe** 0.2883 ◦<br><sub>With its very long neck and brown patches**[,]**</sub><br>**parrot** 0.2769 ◦<br><sub>With its strong beak**[,]**</sub> |
| L14 | **rocket** 0.4394 ◦<br><sub>With a mighty roar**[,]**</sub><br>**canoe** 0.4373 ◦<br><sub>With gentle strokes**[,]**</sub><br>**ostrich** 0.4359 ◦<br><sub>With long powerful legs**[,]**</sub> | **rocket** 0.2191 ◦<br><sub>With a mighty roar**[,]**</sub><br>**giraffe** 0.2139 ◦<br><sub>With its very long neck and brown patches**[,]**</sub><br>**zebra** 0.2089 ◦<br><sub>When it senses trouble**[,]**</sub> |
| L21 | **canoe** 0.4274 ◦<br><sub>With gentle strokes**[,]**</sub><br>**penguin** 0.4132 ◦<br><sub>Like a tiny waiter in a tuxedo**[,]**</sub><br>**rocket** 0.4033 ◦<br><sub>With a mighty roar**[,]**</sub> | **canoe** 0.1869 ◦<br><sub>With gentle strokes**[,]**</sub><br>**penguin** 0.1805 ◦<br><sub>Like a tiny waiter in a tuxedo**[,]**</sub><br>**rocket** 0.1527 ◦<br><sub>With a mighty roar**[,]**</sub> |
| L27 | **strawberry** 0.3604<br><sub>Each strawberry carries**[ about]**</sub><br>**truck** 0.3544 ◦<br><sub>With a loud beep**[,]**</sub><br>**rocket** 0.3525 ◦<br><sub>With a mighty roar**[,]**</sub> | **ambulance** 0.1316<br><sub>Children learn to call for an ambulance by dial**[ing]**</sub><br>**koala** 0.1068<br><sub>A koala sleeps for most of the day, often up**[ to]**</sub><br>**tuba** 0.1049<br><sub>A full-size tuba can weigh as much**[ as]**</sub> |

</details>

<details><summary><b>␣</b> <sub>token 95 · position 94 · id 220</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **penguin** 0.4158 ◦<br><sub>Like a tiny waiter in a tuxedo, the**[ p]**</sub><br>**ostrich** 0.4000 ◦<br><sub>With long powerful legs,**[ the]**</sub><br>**rocket** 0.3944 ◦<br><sub>With a mighty roar,**[ the]**</sub> | **penguin** 0.1378 ◦<br><sub>Like a tiny waiter in a tuxedo, the**[ p]**</sub><br>**rocket** 0.1315 ◦<br><sub>With a mighty roar,**[ the]**</sub><br>**ostrich** 0.1216 ◦<br><sub>With long powerful legs,**[ the]**</sub> |
| L14 | **zebra** 0.2502 ◦<br><sub>On the savanna, a**[ z]**</sub><br>**zebra** 0.2477 ◦<br><sub>Large herds of**[ z]**</sub><br>**penguin** 0.2450 ◦<br><sub>A hungry**[ p]**</sub> | **parrot** 0.1054 ◦<br><sub>Two toes point forward and**[ two]**</sub><br>**sandcastle** 0.0965<br><sub>Wet sand holds a sandcastle together much better than**[ dry]**</sub><br>**swan** 0.0897 ◦<br><sub>Black feathers and a red bill make the**[ black]**</sub> |
| L21 | **penguin** 0.3604 ◦<br><sub>Many kinds of**[ p]**</sub><br>**penguin** 0.3585 ◦<br><sub>Although it has wings, a**[ p]**</sub><br>**penguin** 0.3568 ◦<br><sub>A hungry**[ p]**</sub> | **guitar** 0.1302<br><sub>Around the campfire, a guitar is passed from friend**[ to]**</sub><br>**parrot** 0.1279 ◦<br><sub>Two toes point forward and**[ two]**</sub><br>**strawberry** 0.1251 ◦<br><sub>At pick-your**[-]**</sub> |
| L27 | **pinwheel** 0.2096<br><sub>Four curled points meet at a pin in the pinwheel center**[.]**</sub><br>**ukulele** 0.1781 ◦<br><sub>The name**[ uk]**</sub><br>**ukulele** 0.1778 ◦<br><sub>Strumming down and up gives the**[ uk]**</sub> | **swimming** 0.0988 ◦<br><sub>Breaststroke, backstroke, butterfly, and freestyle are**[ the]**</sub><br>**pinwheel** 0.0966<br><sub>Four curled points meet at a pin in the pinwheel center**[.]**</sub><br>**swimming** 0.0912 ◦<br><sub>Breaststroke, backstroke, butterfly, and freestyle**[ are]**</sub> |

</details>

<details open><summary><b>004</b> <sub>token 96 · position 95 · id 8759</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **robot** 0.2984 ●<br><sub>On distant planets, a**[ robot]**</sub><br>**robot** 0.2891 ●<br><sub>In busy car factories, a**[ robot]**</sub><br>**flute** 0.2845 ◦<br><sub>On quiet mountain hillsides,**[ she]**</sub> | **trumpet** 0.1131<br><sub>Three piston valves on the trumpet are pressed down by**[ three]**</sub><br>**pinwheel** 0.1114 ◦<br><sub>Four curled points meet at a pin in the**[ pin]**</sub><br>**parrot** 0.1092 ◦<br><sub>Two toes point forward and**[ two]**</sub> |
| L14 | **koala** 0.2961<br><sub>Sharp curved claws help the koala grip tree trunks as**[ it]**</sub><br>**ostrich** 0.2779<br><sub>With long powerful legs, the ostrich**[ can]**</sub><br>**submarine** 0.2666<br><sub>From below the surface, the submarine**[ crew]**</sub> | **yo-yo** 0.1226 ●<br><sub>Flicking the wrist sends the yo-y**[o]**</sub><br>**van** 0.1126<br><sub>An ice cream van plays a cheerful tune as**[ it]**</sub><br>**ostrich** 0.1073<br><sub>With long powerful legs, the ostrich**[ can]**</sub> |
| L21 | **submarine** 0.2513<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**rocket** 0.2296<br><sub>With a mighty roar, the rocket blasts off**[ and]**</sub><br>**koala** 0.2250<br><sub>Sharp curved claws help the koala grip tree trunks as**[ it]**</sub> | **tiger** 0.2180<br><sub>A tiger moves**[ quietly]**</sub><br>**tiger** 0.1568<br><sub>A tiger moves quietly through the tall grass on soft padded feet**[.]**</sub><br>**submarine** 0.1559<br><sub>Deep below the ocean waves, a submarine travels**[ quietly]**</sub> |
| L27 | **submarine** 0.2207<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**canoe** 0.2125 ●<br><sub>With gentle strokes, the**[ canoe]**</sub><br>**koala** 0.2031<br><sub>Sharp curved claws help the koala grip tree trunks as**[ it]**</sub> | **submarine** 0.1525<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**canoe** 0.1405 ●<br><sub>With gentle strokes, the**[ canoe]**</sub><br>**archery** 0.1401 ◦<br><sub>In old legends,**[ heroes]**</sub> |

</details>

<details><summary><b>slipped</b> <sub>token 97 · position 96 · id 43578</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **canoe** 0.5981<br><sub>With gentle strokes, the canoe**[ slips]**</sub><br>**banana** 0.5471 ◦<br><sub>In cartoons, someone always**[ slips]**</sub><br>**motorcycle** 0.4865<br><sub>In heavy traffic, a motorcycle can**[ slip]**</sub> | **canoe** 0.3909<br><sub>With gentle strokes, the canoe**[ slips]**</sub><br>**banana** 0.3899 ◦<br><sub>In cartoons, someone always**[ slips]**</sub><br>**motorcycle** 0.2907<br><sub>In heavy traffic, a motorcycle can**[ slip]**</sub> |
| L14 | **canoe** 0.6351<br><sub>With gentle strokes, the canoe**[ slips]**</sub><br>**banana** 0.5255 ◦<br><sub>In cartoons, someone always**[ slips]**</sub><br>**motorcycle** 0.5154<br><sub>In heavy traffic, a motorcycle can**[ slip]**</sub> | **canoe** 0.4331<br><sub>With gentle strokes, the canoe**[ slips]**</sub><br>**banana** 0.3060 ◦<br><sub>In cartoons, someone always**[ slips]**</sub><br>**motorcycle** 0.2615<br><sub>In heavy traffic, a motorcycle can**[ slip]**</sub> |
| L21 | **canoe** 0.5670<br><sub>With gentle strokes, the canoe**[ slips]**</sub><br>**banana** 0.4658 ◦<br><sub>In cartoons, someone always**[ slips]**</sub><br>**motorcycle** 0.4550<br><sub>In heavy traffic, a motorcycle can**[ slip]**</sub> | **canoe** 0.4638<br><sub>With gentle strokes, the canoe**[ slips]**</sub><br>**banana** 0.3843 ◦<br><sub>In cartoons, someone always**[ slips]**</sub><br>**motorcycle** 0.3405<br><sub>In heavy traffic, a motorcycle can**[ slip]**</sub> |
| L27 | **canoe** 0.5583<br><sub>With gentle strokes, the canoe**[ slips]**</sub><br>**scooter** 0.4838<br><sub>Along the boardwalk, a scooter z**[ips]**</sub><br>**airplane** 0.4575<br><sub>From the window seat, kids watch the airplane wing**[ slice]**</sub> | **canoe** 0.3562<br><sub>With gentle strokes, the canoe**[ slips]**</sub><br>**banana** 0.2725 ◦<br><sub>In cartoons, someone always**[ slips]**</sub><br>**scooter** 0.2307<br><sub>Along the boardwalk, a scooter z**[ips]**</sub> |

</details>

<details><summary><b>past</b> <sub>token 98 · position 97 · id 3347</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **bicycle** 0.5082<br><sub>On park paths and quiet streets, a bicycle glides**[ past]**</sub><br>**canoe** 0.5062<br><sub>On a quiet river, a canoe glides**[ past]**</sub><br>**scooter** 0.4788<br><sub>Along the boardwalk, a scooter zips**[ past]**</sub> | **canoe** 0.3375<br><sub>On a quiet river, a canoe glides**[ past]**</sub><br>**bicycle** 0.3350<br><sub>On park paths and quiet streets, a bicycle glides**[ past]**</sub><br>**scooter** 0.3085<br><sub>Along the boardwalk, a scooter zips**[ past]**</sub> |
| L14 | **canoe** 0.5398<br><sub>On a quiet river, a canoe glides**[ past]**</sub><br>**scooter** 0.5194<br><sub>Along the boardwalk, a scooter zips**[ past]**</sub><br>**taxi** 0.5097<br><sub>On busy downtown streets, a taxi weaves**[ through]**</sub> | **canoe** 0.2996<br><sub>On a quiet river, a canoe glides**[ past]**</sub><br>**bicycle** 0.2867<br><sub>On park paths and quiet streets, a bicycle glides**[ past]**</sub><br>**scooter** 0.2828<br><sub>Along the boardwalk, a scooter zips**[ past]**</sub> |
| L21 | **scooter** 0.4588<br><sub>Along the boardwalk, a scooter zips**[ past]**</sub><br>**bicycle** 0.4457<br><sub>On park paths and quiet streets, a bicycle glides**[ past]**</sub><br>**canoe** 0.3916<br><sub>On a quiet river, a canoe glides**[ past]**</sub> | **scooter** 0.3099<br><sub>Along the boardwalk, a scooter zips**[ past]**</sub><br>**bicycle** 0.3016<br><sub>On park paths and quiet streets, a bicycle glides**[ past]**</sub><br>**canoe** 0.2361<br><sub>On a quiet river, a canoe glides**[ past]**</sub> |
| L27 | **scooter** 0.3278<br><sub>Along the boardwalk, a scooter zips**[ past]**</sub><br>**trumpet** 0.3123<br><sub>In jazz clubs, a trumpet solo soars high**[ above]**</sub><br>**tiger** 0.3073<br><sub>A tiger moves quietly**[ through]**</sub> | **scooter** 0.1858<br><sub>Along the boardwalk, a scooter zips**[ past]**</sub><br>**submarine** 0.1821 ◦<br><sub>At the naval base**[,]**</sub><br>**bicycle** 0.1734<br><sub>On park paths and quiet streets, a bicycle glides**[ past]**</sub> |

</details>

<details><summary><b>the</b> <sub>token 99 · position 98 · id 279</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **balloon** 0.5859<br><sub>At birthday parties, a bright balloon bobs above**[ the]**</sub><br>**submarine** 0.5773<br><sub>Deep below the ocean waves, a submarine travels quietly through**[ the]**</sub><br>**kite** 0.5749<br><sub>On breezy beaches, a kite dances high above**[ the]**</sub> | **submarine** 0.2127<br><sub>Deep below the ocean waves, a submarine travels quietly through**[ the]**</sub><br>**violin** 0.2105 ◦<br><sub>Tucked under**[ the]**</sub><br>**submarine** 0.2007 ◦<br><sub>Deep below**[ the]**</sub> |
| L14 | **submarine** 0.5965<br><sub>Deep below the ocean waves, a submarine travels quietly through**[ the]**</sub><br>**kite** 0.5594<br><sub>On breezy beaches, a kite dances high above**[ the]**</sub><br>**duck** 0.5451<br><sub>On the village pond, a duck paddles among**[ the]**</sub> | **submarine** 0.2702<br><sub>Deep below the ocean waves, a submarine travels quietly through**[ the]**</sub><br>**submarine** 0.1761 ◦<br><sub>Deep below**[ the]**</sub><br>**trumpet** 0.1525<br><sub>In jazz clubs, a trumpet solo soars high above**[ the]**</sub> |
| L21 | **submarine** 0.3879<br><sub>Deep below the ocean waves, a submarine travels quietly through**[ the]**</sub><br>**truck** 0.3838 ◦<br><sub>With a loud beep,**[ the]**</sub><br>**bus** 0.3809 ◦<br><sub>The driver opens the doors so**[ the]**</sub> | **submarine** 0.1647 ◦<br><sub>At the naval base,**[ a]**</sub><br>**submarine** 0.1596 ◦<br><sub>At the naval base**[,]**</sub><br>**submarine** 0.1541<br><sub>Deep below the ocean waves, a submarine travels quietly through**[ the]**</sub> |
| L27 | **motorcycle** 0.2882 ◦<br><sub>Police officers patrol**[ the]**</sub><br>**tuba** 0.2816 ◦<br><sub>Its low rumbling voice makes**[ the]**</sub><br>**truck** 0.2768 ◦<br><sub>With a loud beep,**[ the]**</sub> | **submarine** 0.1871 ◦<br><sub>At the naval base**[,]**</sub><br>**submarine** 0.1539 ◦<br><sub>At the naval base,**[ a]**</sub><br>**motorcycle** 0.1371 ◦<br><sub>Police officers patrol the highway**[ on]**</sub> |

</details>

<details><summary><b>security</b> <sub>token 100 · position 99 · id 4868</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **trampoline** 0.3758 ◦<br><sub>A tall**[ safety]**</sub><br>**taxi** 0.3687<br><sub>On busy downtown streets, a taxi weaves through**[ traffic]**</sub><br>**helicopter** 0.3481<br><sub>Over busy highways, a news helicopter hovers to report on**[ traffic]**</sub> | **trampoline** 0.2009 ◦<br><sub>A tall**[ safety]**</sub><br>**tennis** 0.1845<br><sub>At the park, two public tennis courts sit behind a tall**[ fence]**</sub><br>**trampoline** 0.1691<br><sub>The first trampoline was inspired by the**[ safety]**</sub> |
| L14 | **archery** 0.4476 ◦<br><sub>Out on grassy fields behind**[ safety]**</sub><br>**ambulance** 0.4372<br><sub>Children learn to call for an ambulance by dialing the**[ emergency]**</sub><br>**taxi** 0.4162<br><sub>On busy downtown streets, a taxi weaves through**[ traffic]**</sub> | **archery** 0.2690 ◦<br><sub>Out on grassy fields behind**[ safety]**</sub><br>**trampoline** 0.2613<br><sub>The first trampoline was inspired by the**[ safety]**</sub><br>**trampoline** 0.2463 ◦<br><sub>A tall**[ safety]**</sub> |
| L21 | **archery** 0.4115 ◦<br><sub>Out on grassy fields behind**[ safety]**</sub><br>**trampoline** 0.3463 ◦<br><sub>A tall**[ safety]**</sub><br>**trampoline** 0.3052<br><sub>The first trampoline was inspired by the**[ safety]**</sub> | **archery** 0.3339 ◦<br><sub>Out on grassy fields behind**[ safety]**</sub><br>**trampoline** 0.2896 ◦<br><sub>A tall**[ safety]**</sub><br>**trampoline** 0.2539<br><sub>The first trampoline was inspired by the**[ safety]**</sub> |
| L27 | **archery** 0.3440 ◦<br><sub>Out on grassy fields behind**[ safety]**</sub><br>**trampoline** 0.2777 ◦<br><sub>A tall**[ safety]**</sub><br>**taxi** 0.2569<br><sub>On busy downtown streets, a taxi weaves through**[ traffic]**</sub> | **archery** 0.2698 ◦<br><sub>Out on grassy fields behind**[ safety]**</sub><br>**trampoline** 0.2166 ◦<br><sub>A tall**[ safety]**</sub><br>**zebra** 0.1721<br><sub>All day long the zebra nibbles grass and keeps an eye out for**[ danger]**</sub> |

</details>

<details><summary><b>guards</b> <sub>token 101 · position 100 · id 27270</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **motorcycle** 0.4592 ◦<br><sub>Police**[ officers]**</sub><br>**karate** 0.4413<br><sub>Kids earn a new karate belt after showing their skills to the**[ teacher]**</sub><br>**whistle** 0.4342 ◦<br><sub>At the pool, the lif**[eguard]**</sub> | **whistle** 0.2242 ◦<br><sub>At the pool, the lif**[eguard]**</sub><br>**motorcycle** 0.2119 ◦<br><sub>Police**[ officers]**</sub><br>**karate** 0.1947<br><sub>Kids earn a new karate belt after showing their skills to the**[ teacher]**</sub> |
| L14 | **taxi** 0.4506<br><sub>On busy downtown streets, a taxi weaves through**[ traffic]**</sub><br>**balloon** 0.4103<br><sub>At birthday parties, a bright balloon bobs above the heads of**[ guests]**</sub><br>**tiger** 0.3995<br><sub>A tiger moves quietly through the tall**[ grass]**</sub> | **taxi** 0.1752<br><sub>On busy downtown streets, a taxi weaves through**[ traffic]**</sub><br>**airplane** 0.1690<br><sub>High above the clouds, an airplane flies far over oceans and**[ mountains]**</sub><br>**submarine** 0.1634 ◦<br><sub>Deep below the ocean**[ waves]**</sub> |
| L21 | **taxi** 0.3779<br><sub>On busy downtown streets, a taxi weaves through**[ traffic]**</sub><br>**kangaroo** 0.3493<br><sub>Out in the dry Australian outback, a kangaroo bounds over red dusty**[ ground]**</sub><br>**monkey** 0.3431<br><sub>A playful monkey leaps from branch to branch high above the**[ ground]**</sub> | **taxi** 0.2069<br><sub>On busy downtown streets, a taxi weaves through**[ traffic]**</sub><br>**ostrich** 0.2004<br><sub>Two big toes on each foot help the ostrich run across rough**[ ground]**</sub><br>**whistle** 0.1761 ◦<br><sub>Crossing**[ guards]**</sub> |
| L27 | **taxi** 0.3885<br><sub>On busy downtown streets, a taxi weaves through**[ traffic]**</sub><br>**monkey** 0.3864<br><sub>A playful monkey leaps from branch to**[ branch]**</sub><br>**submarine** 0.3759<br><sub>Deep below the ocean waves, a submarine travels**[ quietly]**</sub> | **bicycle** 0.2124<br><sub>On park paths and quiet streets, a bicycle gl**[ides]**</sub><br>**canoe** 0.2036<br><sub>On a quiet river, a canoe gl**[ides]**</sub><br>**taxi** 0.1922<br><sub>On busy downtown streets, a taxi weaves through**[ traffic]**</sub> |

</details>

<details><summary><b>and</b> <sub>token 102 · position 101 · id 323</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **giraffe** 0.5181<br><sub>In the wild, a giraffe wanders the dry plains**[ and]**</sub><br>**robot** 0.5172<br><sub>On distant planets, a robot rover drives over rocks**[ and]**</sub><br>**rocket** 0.4835<br><sub>With a mighty roar, the rocket blasts off**[ and]**</sub> | **rocket** 0.2496<br><sub>With a mighty roar, the rocket blasts off**[ and]**</sub><br>**giraffe** 0.2369<br><sub>In the wild, a giraffe wanders the dry plains**[ and]**</sub><br>**robot** 0.2280<br><sub>On distant planets, a robot rover drives over rocks**[ and]**</sub> |
| L14 | **rocket** 0.5327<br><sub>With a mighty roar, the rocket blasts off**[ and]**</sub><br>**airplane** 0.4826<br><sub>Racing down the runway, the airplane lifts its nose**[ and]**</sub><br>**boat** 0.4809 ◦<br><sub>Tall white sails catch the wind**[ and]**</sub> | **rocket** 0.2323<br><sub>With a mighty roar, the rocket blasts off**[ and]**</sub><br>**harmonica** 0.1765<br><sub>An astronaut once carried a harmonica into space**[ and]**</sub><br>**airplane** 0.1735<br><sub>Racing down the runway, the airplane lifts its nose**[ and]**</sub> |
| L21 | **rocket** 0.4158<br><sub>With a mighty roar, the rocket blasts off**[ and]**</sub><br>**giraffe** 0.3473 ◦<br><sub>Visitors can climb a platform**[ and]**</sub><br>**airplane** 0.3379<br><sub>Racing down the runway, the airplane lifts its nose**[ and]**</sub> | **rocket** 0.2124<br><sub>With a mighty roar, the rocket blasts off**[ and]**</sub><br>**tiger** 0.1972<br><sub>A tiger moves**[ quietly]**</sub><br>**submarine** 0.1827<br><sub>Deep below the ocean waves, a submarine travels**[ quietly]**</sub> |
| L27 | **rocket** 0.2751<br><sub>With a mighty roar, the rocket blasts off**[ and]**</sub><br>**submarine** 0.2480<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**gorilla** 0.2294 ◦<br><sub>Scientists**[ have]**</sub> | **rocket** 0.1415<br><sub>With a mighty roar, the rocket blasts off**[ and]**</sub><br>**submarine** 0.1405<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**gorilla** 0.1402 ◦<br><sub>Scientists**[ have]**</sub> |

</details>

<details><summary><b>made</b> <sub>token 103 · position 102 · id 1903</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **truck** 0.4708<br><sub>Toddlers love pushing a toy truck through the sandbox and**[ making]**</sub><br>**flute** 0.4449 ◦<br><sub>A player blows across the hole, not into it, to**[ make]**</sub><br>**robot** 0.4397<br><sub>On distant planets, a robot rover drives over rocks and**[ takes]**</sub> | **truck** 0.3320<br><sub>Toddlers love pushing a toy truck through the sandbox and**[ making]**</sub><br>**flute** 0.2919 ◦<br><sub>A player blows across the hole, not into it, to**[ make]**</sub><br>**monkey** 0.2872<br><sub>Little ones laugh as the monkey**[ makes]**</sub> |
| L14 | **truck** 0.5811<br><sub>Toddlers love pushing a toy truck through the sandbox and**[ making]**</sub><br>**monkey** 0.5385<br><sub>Little ones laugh as the monkey**[ makes]**</sub><br>**harmonica** 0.5138<br><sub>A harmonica player cups both hands to**[ make]**</sub> | **truck** 0.4186<br><sub>Toddlers love pushing a toy truck through the sandbox and**[ making]**</sub><br>**pinwheel** 0.3691 ◦<br><sub>Kids**[ make]**</sub><br>**monkey** 0.3654<br><sub>Little ones laugh as the monkey**[ makes]**</sub> |
| L21 | **monkey** 0.4046<br><sub>Little ones laugh as the monkey**[ makes]**</sub><br>**elephant** 0.4017<br><sub>Across Africa and Asia, the elephant**[ makes]**</sub><br>**grape** 0.4005<br><sub>In a backyard arbor, a grape vine**[ makes]**</sub> | **grape** 0.4169<br><sub>In a backyard arbor, a grape vine**[ makes]**</sub><br>**monkey** 0.4138<br><sub>Little ones laugh as the monkey**[ makes]**</sub><br>**elephant** 0.4079<br><sub>Across Africa and Asia, the elephant**[ makes]**</sub> |
| L27 | **elephant** 0.3842<br><sub>Across Africa and Asia, the elephant**[ makes]**</sub><br>**grape** 0.3729<br><sub>In a backyard arbor, a grape vine**[ makes]**</sub><br>**monkey** 0.3524<br><sub>Little ones laugh as the monkey**[ makes]**</sub> | **grape** 0.3584<br><sub>In a backyard arbor, a grape vine**[ makes]**</sub><br>**elephant** 0.3565<br><sub>Across Africa and Asia, the elephant**[ makes]**</sub><br>**monkey** 0.3193<br><sub>Little ones laugh as the monkey**[ makes]**</sub> |

</details>

<details><summary><b>her</b> <sub>token 104 · position 103 · id 1077</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **elephant** 0.4648<br><sub>Across Africa and Asia, the elephant makes**[ its]**</sub><br>**whistle** 0.4375<br><sub>A tiny ball rattles inside the whistle to make**[ its]**</sub><br>**kangaroo** 0.4227<br><sub>The mother kangaroo carries**[ her]**</sub> | **doll** 0.2740<br><sub>On sleepovers, a friend often brings a favorite doll in**[ her]**</sub><br>**elephant** 0.2724<br><sub>Across Africa and Asia, the elephant makes**[ its]**</sub><br>**kangaroo** 0.2600<br><sub>The mother kangaroo carries**[ her]**</sub> |
| L14 | **swan** 0.4813<br><sub>Among the reeds at the edge of the river, a swan builds**[ its]**</sub><br>**elephant** 0.4716<br><sub>Across Africa and Asia, the elephant makes**[ its]**</sub><br>**kangaroo** 0.4598<br><sub>The mother kangaroo carries**[ her]**</sub> | **elephant** 0.2620<br><sub>Across Africa and Asia, the elephant makes**[ its]**</sub><br>**doll** 0.2612<br><sub>On sleepovers, a friend often brings a favorite doll in**[ her]**</sub><br>**crayon** 0.2223<br><sub>Toddlers grip a fat crayon in their fist to scribble**[ their]**</sub> |
| L21 | **submarine** 0.4948<br><sub>A submarine uses sound waves called sonar to find**[ its]**</sub><br>**elephant** 0.4674<br><sub>Across Africa and Asia, the elephant makes**[ its]**</sub><br>**harp** 0.3879<br><sub>At weddings, soft harp music often plays as guests find**[ their]**</sub> | **submarine** 0.4546<br><sub>A submarine uses sound waves called sonar to find**[ its]**</sub><br>**elephant** 0.4177<br><sub>Across Africa and Asia, the elephant makes**[ its]**</sub><br>**harp** 0.3455<br><sub>At weddings, soft harp music often plays as guests find**[ their]**</sub> |
| L27 | **elephant** 0.4236<br><sub>Across Africa and Asia, the elephant makes**[ its]**</sub><br>**submarine** 0.3742<br><sub>A submarine uses sound waves called sonar to find**[ its]**</sub><br>**rocket** 0.3286<br><sub>A rocket carried the first astronauts all**[ the]**</sub> | **elephant** 0.3693<br><sub>Across Africa and Asia, the elephant makes**[ its]**</sub><br>**submarine** 0.3033<br><sub>A submarine uses sound waves called sonar to find**[ its]**</sub><br>**harp** 0.2229<br><sub>At weddings, soft harp music often plays as guests find**[ their]**</sub> |

</details>

<details><summary><b>way</b> <sub>token 105 · position 104 · id 1648</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **submarine** 0.4885<br><sub>A submarine uses sound waves called sonar to find its**[ way]**</sub><br>**tiger** 0.3816<br><sub>A tiger moves quietly**[ through]**</sub><br>**submarine** 0.3684<br><sub>Deep below the ocean waves, a submarine travels quietly**[ through]**</sub> | **submarine** 0.3442<br><sub>A submarine uses sound waves called sonar to find its**[ way]**</sub><br>**bowling** 0.2218 ◦<br><sub>On rainy weekends, families**[ head]**</sub><br>**rocket** 0.1832<br><sub>A rocket carried the first astronauts all the**[ way]**</sub> |
| L14 | **submarine** 0.4777<br><sub>A submarine uses sound waves called sonar to find its**[ way]**</sub><br>**rocket** 0.4041<br><sub>With a mighty roar, the rocket blasts off and climbs**[ toward]**</sub><br>**submarine** 0.3905<br><sub>Deep below the ocean waves, a submarine travels quietly**[ through]**</sub> | **submarine** 0.3154<br><sub>A submarine uses sound waves called sonar to find its**[ way]**</sub><br>**taxi** 0.2364<br><sub>The driver of a taxi knows the fastest**[ way]**</sub><br>**rocket** 0.2134<br><sub>A rocket carried the first astronauts all the**[ way]**</sub> |
| L21 | **submarine** 0.4245<br><sub>A submarine uses sound waves called sonar to find its**[ way]**</sub><br>**rocket** 0.4233<br><sub>A rocket carried the first astronauts all the**[ way]**</sub><br>**submarine** 0.3998<br><sub>Deep below the ocean waves, a submarine**[ travels]**</sub> | **submarine** 0.2920<br><sub>A submarine uses sound waves called sonar to find its**[ way]**</sub><br>**rocket** 0.2887<br><sub>A rocket carried the first astronauts all the**[ way]**</sub><br>**bowling** 0.2494 ◦<br><sub>On rainy weekends, families**[ head]**</sub> |
| L27 | **rocket** 0.4538<br><sub>A rocket carried the first astronauts all the**[ way]**</sub><br>**submarine** 0.4419<br><sub>Deep below the ocean waves, a submarine**[ travels]**</sub><br>**bowling** 0.4323 ◦<br><sub>On rainy weekends, families**[ head]**</sub> | **bowling** 0.2423 ◦<br><sub>On rainy weekends, families**[ head]**</sub><br>**rocket** 0.2331<br><sub>A rocket carried the first astronauts all the**[ way]**</sub><br>**submarine** 0.2169<br><sub>Deep below the ocean waves, a submarine**[ travels]**</sub> |

</details>

<details><summary><b>to</b> <sub>token 106 · position 105 · id 311</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **duck** 0.5212<br><sub>A mother duck leads a line of fluffy ducklings to**[ the]**</sub><br>**van** 0.4704<br><sub>In the school parking lot, a van waits to carry the team**[ to]**</sub><br>**bus** 0.4686<br><sub>Each morning the bus travels along country roads**[ to]**</sub> | **duck** 0.3270<br><sub>A mother duck leads a line of fluffy ducklings to**[ the]**</sub><br>**bus** 0.2841<br><sub>Each morning the bus travels along country roads**[ to]**</sub><br>**rocket** 0.2746<br><sub>With a mighty roar, the rocket blasts off and climbs**[ toward]**</sub> |
| L14 | **duck** 0.4900<br><sub>A mother duck leads a line of fluffy ducklings to**[ the]**</sub><br>**rocket** 0.4746<br><sub>With a mighty roar, the rocket blasts off and climbs**[ toward]**</sub><br>**bus** 0.4673<br><sub>Each morning the bus travels along country roads**[ to]**</sub> | **submarine** 0.2680<br><sub>A tiny research submarine can carry scientists**[ to]**</sub><br>**duck** 0.2485<br><sub>A mother duck leads a line of fluffy ducklings to**[ the]**</sub><br>**rocket** 0.2403<br><sub>With a mighty roar, the rocket blasts off and climbs**[ toward]**</sub> |
| L21 | **tractor** 0.3790 ◦<br><sub>At the county fair, kids climb up**[ to]**</sub><br>**rocket** 0.3736<br><sub>With a mighty roar, the rocket blasts off and climbs**[ toward]**</sub><br>**bus** 0.3726<br><sub>Each morning the bus travels along country roads**[ to]**</sub> | **tractor** 0.2050 ◦<br><sub>At the county fair, kids climb up**[ to]**</sub><br>**duck** 0.2004<br><sub>A mother duck leads a line of fluffy ducklings**[ to]**</sub><br>**submarine** 0.1932<br><sub>A tiny research submarine can carry scientists**[ to]**</sub> |
| L27 | **rocket** 0.4109<br><sub>With a mighty roar, the rocket blasts off and climbs**[ toward]**</sub><br>**truck** 0.3768<br><sub>With a loud beep, the truck backs up slowly**[ into]**</sub><br>**tiger** 0.3654<br><sub>A tiger moves quietly**[ through]**</sub> | **rocket** 0.1665<br><sub>With a mighty roar, the rocket blasts off and climbs**[ toward]**</sub><br>**rocket** 0.1390 ◦<br><sub>At the launch pad**[,]**</sub><br>**submarine** 0.1242<br><sub>A tiny research submarine can carry scientists**[ to]**</sub> |

</details>

<details><summary><b>the</b> <sub>token 107 · position 106 · id 279</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **duck** 0.6629<br><sub>A mother duck leads a line of fluffy ducklings to**[ the]**</sub><br>**tiger** 0.6422<br><sub>Everyone holds their breath when the tiger walks right up to**[ the]**</sub><br>**ambulance** 0.6418<br><sub>On remote islands, a flying ambulance carries sick people to**[ the]**</sub> | **duck** 0.3430<br><sub>A mother duck leads a line of fluffy ducklings to**[ the]**</sub><br>**tiger** 0.2941<br><sub>Everyone holds their breath when the tiger walks right up to**[ the]**</sub><br>**rocket** 0.2926<br><sub>A rocket carried the first astronauts all the way to**[ the]**</sub> |
| L14 | **duck** 0.5531<br><sub>A mother duck leads a line of fluffy ducklings to**[ the]**</sub><br>**truck** 0.5456<br><sub>With a loud beep, the truck backs up slowly into**[ the]**</sub><br>**shelf** 0.5402 ◦<br><sub>Dad needed a ladder to reach**[ the]**</sub> | **duck** 0.1893<br><sub>A mother duck leads a line of fluffy ducklings to**[ the]**</sub><br>**shelf** 0.1767 ◦<br><sub>Dad needed a ladder to reach**[ the]**</sub><br>**submarine** 0.1749<br><sub>Deep below the ocean waves, a submarine travels quietly through**[ the]**</sub> |
| L21 | **shelf** 0.3952 ◦<br><sub>Dad needed a ladder to reach**[ the]**</sub><br>**archery** 0.3904<br><sub>Campers cheer when a friend's archery arrow lands near**[ the]**</sub><br>**gymnastics** 0.3874 ◦<br><sub>Soft blue mats cover the floor of**[ the]**</sub> | **shelf** 0.1765 ◦<br><sub>Dad needed a ladder to reach**[ the]**</sub><br>**gymnastics** 0.1761 ◦<br><sub>Soft blue mats cover the floor of**[ the]**</sub><br>**van** 0.1661 ◦<br><sub>The sliding door of**[ the]**</sub> |
| L27 | **robot** 0.2898<br><sub>A vacuum robot zooms around**[ the]**</sub><br>**gymnastics** 0.2854 ◦<br><sub>Soft blue mats cover the floor of**[ the]**</sub><br>**truck** 0.2834 ◦<br><sub>With a loud beep,**[ the]**</sub> | **truck** 0.1640 ◦<br><sub>With a loud beep,**[ the]**</sub><br>**gymnastics** 0.1595 ◦<br><sub>Soft blue mats cover the floor of**[ the]**</sub><br>**truck** 0.1377<br><sub>With a loud beep, the truck backs up slowly into**[ the]**</sub> |

</details>

<details><summary><b>heart</b> <sub>token 108 · position 107 · id 4851</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **archery** 0.4224<br><sub>Steady breathing and a calm aim help archery shots hit the**[ center]**</sub><br>**drum** 0.4099 ◦<br><sub>Hitting the**[ center]**</sub><br>**submarine** 0.4073<br><sub>A tiny research submarine can carry scientists to the deepest**[ parts]**</sub> | **submarine** 0.2532<br><sub>A tiny research submarine can carry scientists to the deepest**[ parts]**</sub><br>**archery** 0.2442<br><sub>Steady breathing and a calm aim help archery shots hit the**[ center]**</sub><br>**drum** 0.2375 ◦<br><sub>Hitting the**[ center]**</sub> |
| L14 | **submarine** 0.4556<br><sub>A tiny research submarine can carry scientists to the deepest**[ parts]**</sub><br>**shelf** 0.4504 ◦<br><sub>Dad needed a ladder to reach the**[ top]**</sub><br>**archery** 0.4378<br><sub>Steady breathing and a calm aim help archery shots hit the**[ center]**</sub> | **submarine** 0.3015<br><sub>A tiny research submarine can carry scientists to the deepest**[ parts]**</sub><br>**archery** 0.2464<br><sub>Steady breathing and a calm aim help archery shots hit the**[ center]**</sub><br>**shelf** 0.2208 ◦<br><sub>Dad needed a ladder to reach the**[ top]**</sub> |
| L21 | **strawberry** 0.4589<br><sub>A strawberry is red and**[ heart]**</sub><br>**submarine** 0.4094<br><sub>A tiny research submarine can carry scientists to the deepest**[ parts]**</sub><br>**swan** 0.3882 ◦<br><sub>Among the reeds at the**[ edge]**</sub> | **strawberry** 0.4212<br><sub>A strawberry is red and**[ heart]**</sub><br>**submarine** 0.2767<br><sub>A tiny research submarine can carry scientists to the deepest**[ parts]**</sub><br>**swan** 0.2255 ◦<br><sub>Among the reeds at the**[ edge]**</sub> |
| L27 | **submarine** 0.5325<br><sub>A tiny research submarine can carry scientists to the deepest**[ parts]**</sub><br>**swan** 0.5153 ◦<br><sub>Among the reeds at the**[ edge]**</sub><br>**strawberry** 0.4804<br><sub>A strawberry is red and**[ heart]**</sub> | **strawberry** 0.2974<br><sub>A strawberry is red and**[ heart]**</sub><br>**submarine** 0.2509<br><sub>A tiny research submarine can carry scientists to the deepest**[ parts]**</sub><br>**balloon** 0.1846<br><sub>At birthday parties, a bright balloon bobs above the**[ heads]**</sub> |

</details>

<details><summary><b>of</b> <sub>token 109 · position 108 · id 315</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **submarine** 0.5053<br><sub>A tiny research submarine can carry scientists to the deepest parts**[ of]**</sub><br>**pineapple** 0.4526<br><sub>In warm sunny fields, a pineapple grows in the middle**[ of]**</sub><br>**volleyball** 0.4384 ◦<br><sub>A tall net stretches across the middle**[ of]**</sub> | **submarine** 0.2783<br><sub>A tiny research submarine can carry scientists to the deepest parts**[ of]**</sub><br>**seesaw** 0.2503 ◦<br><sub>Sitting closer to the middle**[ of]**</sub><br>**pineapple** 0.2433<br><sub>In warm sunny fields, a pineapple grows in the middle**[ of]**</sub> |
| L14 | **submarine** 0.5371<br><sub>A tiny research submarine can carry scientists to the deepest parts**[ of]**</sub><br>**sandcastle** 0.5042<br><sub>On sunny beaches, a sandcastle rises near the edge**[ of]**</sub><br>**swan** 0.4896 ◦<br><sub>Among the reeds at the edge**[ of]**</sub> | **submarine** 0.3078<br><sub>A tiny research submarine can carry scientists to the deepest parts**[ of]**</sub><br>**pineapple** 0.2901<br><sub>In warm sunny fields, a pineapple grows in the middle**[ of]**</sub><br>**drum** 0.2589<br><sub>In the marching band, a bass drum booms at the front**[ of]**</sub> |
| L21 | **drum** 0.4378<br><sub>In the marching band, a bass drum booms at the front**[ of]**</sub><br>**xylophone** 0.4233 ◦<br><sub>Near the timpani at the back**[ of]**</sub><br>**swan** 0.4018 ◦<br><sub>Among the reeds at the edge**[ of]**</sub> | **drum** 0.2729<br><sub>In the marching band, a bass drum booms at the front**[ of]**</sub><br>**tuba** 0.2217 ◦<br><sub>At the back**[ of]**</sub><br>**xylophone** 0.2150 ◦<br><sub>Near the timpani at the back**[ of]**</sub> |
| L27 | **drum** 0.5024<br><sub>In the marching band, a bass drum booms at the front**[ of]**</sub><br>**xylophone** 0.4735 ◦<br><sub>Near the timpani at the back**[ of]**</sub><br>**helicopter** 0.4727 ◦<br><sub>On the roof**[ of]**</sub> | **drum** 0.2418<br><sub>In the marching band, a bass drum booms at the front**[ of]**</sub><br>**sandcastle** 0.1726<br><sub>On sunny beaches, a sandcastle rises near the edge**[ of]**</sub><br>**seesaw** 0.1587 ◦<br><sub>Sitting closer to the middle**[ of]**</sub> |

</details>

<details><summary><b>the</b> <sub>token 110 · position 109 · id 279</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **shelf** 0.6440<br><sub>Dad needed a ladder to reach the top shelf of**[ the]**</sub><br>**sandcastle** 0.6413<br><sub>On sunny beaches, a sandcastle rises near the edge of**[ the]**</sub><br>**tuba** 0.6388<br><sub>Its low rumbling voice makes the tuba the bass of**[ the]**</sub> | **tuba** 0.3242<br><sub>Its low rumbling voice makes the tuba the bass of**[ the]**</sub><br>**shelf** 0.2634<br><sub>Dad needed a ladder to reach the top shelf of**[ the]**</sub><br>**sandcastle** 0.2537<br><sub>On sunny beaches, a sandcastle rises near the edge of**[ the]**</sub> |
| L14 | **sandcastle** 0.5721<br><sub>On sunny beaches, a sandcastle rises near the edge of**[ the]**</sub><br>**swan** 0.5663 ◦<br><sub>Among the reeds at the edge of**[ the]**</sub><br>**shelf** 0.5410<br><sub>Dad needed a ladder to reach the top shelf of**[ the]**</sub> | **sandcastle** 0.2658<br><sub>The rising tide slowly washes the sandcastle away at the end of**[ the]**</sub><br>**sandcastle** 0.2622<br><sub>On sunny beaches, a sandcastle rises near the edge of**[ the]**</sub><br>**swan** 0.2458 ◦<br><sub>Among the reeds at the edge of**[ the]**</sub> |
| L21 | **helicopter** 0.4619 ◦<br><sub>On the roof of**[ the]**</sub><br>**tuba** 0.4420 ◦<br><sub>At the back of**[ the]**</sub><br>**gymnastics** 0.4407 ◦<br><sub>Soft blue mats cover the floor of**[ the]**</sub> | **helicopter** 0.2142 ◦<br><sub>On the roof of**[ the]**</sub><br>**tuba** 0.1960 ◦<br><sub>At the back of**[ the]**</sub><br>**ambulance** 0.1831<br><sub>Outside the emergency room, an ambulance parks beside**[ the]**</sub> |
| L27 | **helicopter** 0.3726 ◦<br><sub>On the roof of**[ the]**</sub><br>**trampoline** 0.3652 ◦<br><sub>A tall safety net circles**[ the]**</sub><br>**robot** 0.3492<br><sub>A vacuum robot zooms around**[ the]**</sub> | **helicopter** 0.1880 ◦<br><sub>On the roof of**[ the]**</sub><br>**trampoline** 0.1713 ◦<br><sub>A tall safety net circles**[ the]**</sub><br>**taxi** 0.1575 ◦<br><sub>Inside**[ the]**</sub> |

</details>

<details><summary><b>complex</b> <sub>token 111 · position 110 · id 6485</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **duck** 0.5003 ◦<br><sub>Visitors to the**[ park]**</sub><br>**golf** 0.4793<br><sub>Grandpa rides a little cart around the golf**[ course]**</sub><br>**helicopter** 0.4776 ◦<br><sub>On the roof of the**[ hospital]**</sub> | **truck** 0.2252 ◦<br><sub>Near the**[ building]**</sub><br>**duck** 0.1939 ◦<br><sub>Visitors to the**[ park]**</sub><br>**taxi** 0.1805<br><sub>The driver of a taxi knows the fastest way across the whole**[ city]**</sub> |
| L14 | **eagle** 0.4073<br><sub>Bird watchers use binoculars to follow an eagle circling over the**[ valley]**</sub><br>**golf** 0.4070<br><sub>Grandpa rides a little cart around the golf**[ course]**</sub><br>**soccer** 0.3873<br><sub>On Saturday mornings, kids in bright jerseys chase the soccer ball across the**[ park]**</sub> | **truck** 0.1547 ◦<br><sub>Near the**[ building]**</sub><br>**shelf** 0.1450<br><sub>Dad needed a ladder to reach the top shelf of the**[ closet]**</sub><br>**taxi** 0.1447<br><sub>The driver of a taxi knows the fastest way across the whole**[ city]**</sub> |
| L21 | **parrot** 0.4541<br><sub>In warm tropical rainforests, a parrot flies between the tall treet**[ops]**</sub><br>**panda** 0.4273<br><sub>High in the misty mountains of China, a panda roams cool bamboo**[ forests]**</sub><br>**airplane** 0.4216<br><sub>Racing down the runway, the airplane lifts its nose and rises into the**[ sky]**</sub> | **parrot** 0.1658<br><sub>In warm tropical rainforests, a parrot flies between the tall treet**[ops]**</sub><br>**giraffe** 0.1487<br><sub>In the wild, a giraffe wanders the dry plains and open wood**[lands]**</sub><br>**rocket** 0.1479<br><sub>With a mighty roar, the rocket blasts off and climbs toward**[ space]**</sub> |
| L27 | **train** 0.4902<br><sub>Through hills and tunnels, a freight train winds across the**[ countryside]**</sub><br>**trumpet** 0.4715<br><sub>In jazz clubs, a trumpet solo soars high above the brass**[ section]**</sub><br>**parrot** 0.4692<br><sub>In warm tropical rainforests, a parrot flies between the tall treet**[ops]**</sub> | **trumpet** 0.1320<br><sub>In jazz clubs, a trumpet solo soars high above the brass**[ section]**</sub><br>**giraffe** 0.1269<br><sub>In the wild, a giraffe wanders the dry plains and open wood**[lands]**</sub><br>**tennis** 0.1258<br><sub>Families often take a tennis lesson together at the local**[ club]**</sub> |

</details>

<details><summary><b>.</b> <sub>token 112 · position 111 · id 13</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **koala** 0.4928<br><sub>Sharp curved claws help the koala grip tree trunks as it climbs**[.]**</sub><br>**elephant** 0.4915<br><sub>Across Africa and Asia, the elephant makes its home in forests and grasslands**[.]**</sub><br>**zebra** 0.4867<br><sub>All day long the zebra nibbles grass and keeps an eye out for danger**[.]**</sub> | **elephant** 0.1326<br><sub>Across Africa and Asia, the elephant makes its home in forests and grasslands**[.]**</sub><br>**koala** 0.1309<br><sub>Sharp curved claws help the koala grip tree trunks as it climbs**[.]**</sub><br>**tiger** 0.1201<br><sub>Unlike most cats, the tiger enjoys splashing and cooling off in water**[.]**</sub> |
| L14 | **rocket** 0.4232<br><sub>With a mighty roar, the rocket blasts off and climbs toward space**[.]**</sub><br>**canoe** 0.4137<br><sub>With gentle strokes, the canoe slips silently across the still water**[.]**</sub><br>**tiger** 0.4107<br><sub>A tiger moves quietly through the tall grass on soft padded feet**[.]**</sub> | **tennis** 0.1347<br><sub>Scoring in tennis uses odd words like love, deuce,**[ and]**</sub><br>**owl** 0.1123<br><sub>At night, the owl flies silently while hunting for mice in the fields**[.]**</sub><br>**swan** 0.1025<br><sub>Snowy white feathers cover the swan, and its long neck bends gracefully**[.]**</sub> |
| L21 | **submarine** 0.4494<br><sub>Deep below the ocean waves, a submarine travels quietly through the dark**[.]**</sub><br>**rocket** 0.4395<br><sub>With a mighty roar, the rocket blasts off and climbs toward space**[.]**</sub><br>**penguin** 0.4373<br><sub>A hungry penguin dives deep into the sea to catch small fish**[.]**</sub> | **submarine** 0.2005<br><sub>Deep below the ocean waves, a submarine travels quietly through the dark**[.]**</sub><br>**penguin** 0.1995<br><sub>A hungry penguin dives deep into the sea to catch small fish**[.]**</sub><br>**owl** 0.1805<br><sub>Deep in the forest, an owl rests in a hollow tree during the day**[.]**</sub> |
| L27 | **submarine** 0.3949<br><sub>From below the surface, the submarine crew peeks out through a periscope**[.]**</sub><br>**owl** 0.3945<br><sub>Deep in the forest, an owl rests in a hollow tree during the day**[.]**</sub><br>**submarine** 0.3836<br><sub>Deep below the ocean waves, a submarine travels quietly through the dark**[.]**</sub> | **owl** 0.1814<br><sub>Deep in the forest, an owl rests in a hollow tree during the day**[.]**</sub><br>**submarine** 0.1759<br><sub>Deep below the ocean waves, a submarine travels quietly through the dark**[.]**</sub><br>**penguin** 0.1516<br><sub>A hungry penguin dives deep into the sea to catch small fish**[.]**</sub> |

</details>

<details><summary><b>But</b> <sub>token 113 · position 112 · id 2030</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **rocket** 0.2734<br><sub>With a mighty roar, the rocket blasts off and climbs toward space**[.]**</sub><br>**gorilla** 0.2685 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub><br>**shelf** 0.2642<br><sub>A floating shelf hides its supports inside the wall,**[ so]**</sub> | **saxophone** 0.1839 ◦<br><sub>Although it is made of brass**[,]**</sub><br>**penguin** 0.1690 ◦<br><sub>Although it has wings**[,]**</sub><br>**ostrich** 0.1578 ◦<br><sub>Although it is a bird**[,]**</sub> |
| L14 | **submarine** 0.3121 ◦<br><sub>Deep below the ocean waves,**[ a]**</sub><br>**gorilla** 0.3103 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub><br>**tractor** 0.3080 ◦<br><sub>Slow**[ but]**</sub> | **tractor** 0.1803 ◦<br><sub>Slow**[ but]**</sub><br>**balloon** 0.1132<br><sub>A helium balloon slowly shrinks**[ because]**</sub><br>**ostrich** 0.1125 ◦<br><sub>Although it is a bird**[,]**</sub> |
| L21 | **rocket** 0.2969<br><sub>At the launch pad, a rocket stands upright, waiting for the countdown**[.]**</sub><br>**penguin** 0.2930<br><sub>A hungry penguin dives deep into the sea to catch small fish**[.]**</sub><br>**submarine** 0.2871<br><sub>Deep below the ocean waves, a submarine travels quietly through the dark**[.]**</sub> | **penguin** 0.1773<br><sub>A hungry penguin dives deep into the sea to catch small fish**[.]**</sub><br>**sandcastle** 0.1337<br><sub>Brothers and sisters team up to dig a sandcastle moat**[ before]**</sub><br>**doll** 0.1304<br><sub>On sleepovers, a friend often brings a favorite doll in her backpack**[.]**</sub> |
| L27 | **owl** 0.3321 ◦<br><sub>Deep in the forest**[,]**</sub><br>**elephant** 0.3207<br><sub>People say an elephant never forgets,**[ because]**</sub><br>**submarine** 0.3111 ◦<br><sub>At the naval base**[,]**</sub> | **penguin** 0.1670<br><sub>A hungry penguin dives deep into the sea to catch small fish**[.]**</sub><br>**elephant** 0.1402<br><sub>People say an elephant never forgets,**[ because]**</sub><br>**owl** 0.1230<br><sub>Deep in the forest, an owl rests in a hollow tree during the day**[.]**</sub> |

</details>

<details><summary><b>little</b> <sub>token 114 · position 113 · id 2697</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **hockey** 0.4842 ◦<br><sub>**[Little]**</sub><br>**strawberry** 0.4842 ◦<br><sub>**[Little]**</sub><br>**monkey** 0.4842 ◦<br><sub>**[Little]**</sub> | **hockey** 0.4170 ◦<br><sub>**[Little]**</sub><br>**strawberry** 0.4170 ◦<br><sub>**[Little]**</sub><br>**monkey** 0.4170 ◦<br><sub>**[Little]**</sub> |
| L14 | **bowling** 0.4462 ◦<br><sub>Bumpers in the gutters help**[ little]**</sub><br>**potato** 0.4429<br><sub>A potato is lumpy and brown with**[ little]**</sub><br>**monkey** 0.4419 ◦<br><sub>**[Little]**</sub> | **hockey** 0.4033 ◦<br><sub>**[Little]**</sub><br>**strawberry** 0.4033 ◦<br><sub>**[Little]**</sub><br>**monkey** 0.4033 ◦<br><sub>**[Little]**</sub> |
| L21 | **hockey** 0.4503 ◦<br><sub>**[Little]**</sub><br>**strawberry** 0.4503 ◦<br><sub>**[Little]**</sub><br>**monkey** 0.4503 ◦<br><sub>**[Little]**</sub> | **hockey** 0.4879 ◦<br><sub>**[Little]**</sub><br>**monkey** 0.4879 ◦<br><sub>**[Little]**</sub><br>**strawberry** 0.4879 ◦<br><sub>**[Little]**</sub> |
| L27 | **hockey** 0.4787 ◦<br><sub>**[Little]**</sub><br>**monkey** 0.4787 ◦<br><sub>**[Little]**</sub><br>**strawberry** 0.4787 ◦<br><sub>**[Little]**</sub> | **hockey** 0.3871 ◦<br><sub>**[Little]**</sub><br>**strawberry** 0.3871 ◦<br><sub>**[Little]**</sub><br>**monkey** 0.3871 ◦<br><sub>**[Little]**</sub> |

</details>

<details><summary><b>did</b> <sub>token 115 · position 114 · id 1550</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **doll** 0.2233 ◦<br><sub>Long**[ before]**</sub><br>**lamp** 0.2233 ◦<br><sub>Long**[ before]**</sub><br>**potato** 0.2227 ◦<br><sub>Deep**[ in]**</sub> | **grape** 0.1323 ◦<br><sub>**[Do]**</sub><br>**strawberry** 0.1266 ◦<br><sub>**[Little]**</sub><br>**monkey** 0.1266 ◦<br><sub>**[Little]**</sub> |
| L14 | **doll** 0.2658 ◦<br><sub>Long**[ before]**</sub><br>**lamp** 0.2658 ◦<br><sub>Long**[ before]**</sub><br>**robin** 0.2266 ◦<br><sub>Early**[ in]**</sub> | **grape** 0.1760 ◦<br><sub>**[Do]**</sub><br>**lamp** 0.1351 ◦<br><sub>Long**[ before]**</sub><br>**doll** 0.1351 ◦<br><sub>Long**[ before]**</sub> |
| L21 | **checkers** 0.3297 ◦<br><sub>Little brothers shout king me**[ whenever]**</sub><br>**lamp** 0.3243 ◦<br><sub>Long**[ before]**</sub><br>**doll** 0.3243 ◦<br><sub>Long**[ before]**</sub> | **canoe** 0.1557 ◦<br><sub>With gentle strokes**[,]**</sub><br>**lamp** 0.1519 ◦<br><sub>Long**[ before]**</sub><br>**doll** 0.1519 ◦<br><sub>Long**[ before]**</sub> |
| L27 | **van** 0.4331<br><sub>An ice cream van plays a cheerful tune**[ as]**</sub><br>**truck** 0.4236 ◦<br><sub>With a loud beep**[,]**</sub><br>**airplane** 0.4216 ◦<br><sub>From the window seat**[,]**</sub> | **airplane** 0.1346 ◦<br><sub>From the window seat**[,]**</sub><br>**lamp** 0.1330 ◦<br><sub>Long**[ before]**</sub><br>**doll** 0.1330 ◦<br><sub>Long**[ before]**</sub> |

</details>

<details><summary><b>I</b> <sub>token 116 · position 115 · id 358</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **flute** 0.3346 ◦<br><sub>On quiet mountain hillsides,**[ she]**</sub><br>**skiing** 0.3221 ◦<br><sub>Turning the ski tips together slows**[ you]**</sub><br>**puzzle** 0.3191<br><sub>On rainy days, a puzzle spread across**[ the]**</sub> | **bed** 0.1604<br><sub>A water bed is filled with water and wobbles when**[ you]**</sub><br>**skiing** 0.1582 ◦<br><sub>Turning the ski tips together slows**[ you]**</sub><br>**flute** 0.1490 ◦<br><sub>On quiet mountain hillsides,**[ she]**</sub> |
| L14 | **bed** 0.3021<br><sub>A water bed is filled with water and wobbles when**[ you]**</sub><br>**skiing** 0.2917 ◦<br><sub>Turning the ski tips together slows**[ you]**</sub><br>**peach** 0.2710<br><sub>Biting into a ripe peach sends sweet juice running down**[ your]**</sub> | **bed** 0.1425<br><sub>A water bed is filled with water and wobbles when**[ you]**</sub><br>**skiing** 0.1341 ◦<br><sub>Turning the ski tips together slows**[ you]**</sub><br>**marbles** 0.1325<br><sub>Grandpa teaches the kids to shoot marbles the way**[ he]**</sub> |
| L21 | **camel** 0.3380<br><sub>The hump of a camel stores fat, not water as many**[ people]**</sub><br>**ambulance** 0.3074 ◦<br><sub>During school visits, paramedics let**[ kids]**</sub><br>**bed** 0.3062<br><sub>Young kids love jumping on the bed even though**[ they]**</sub> | **camel** 0.2259<br><sub>The hump of a camel stores fat, not water as many**[ people]**</sub><br>**bed** 0.1800<br><sub>Young kids love jumping on the bed even though**[ they]**</sub><br>**ambulance** 0.1670 ◦<br><sub>During school visits, paramedics let**[ kids]**</sub> |
| L27 | **whistle** 0.4050<br><sub>Blowing hard into a whistle makes a loud blast everyone**[ can]**</sub><br>**puzzle** 0.4040<br><sub>The picture on the box shows what the finished puzzle**[ will]**</sub><br>**puzzle** 0.3985<br><sub>Grandma keeps a half-finished puzzle out so**[ visitors]**</sub> | **camel** 0.1836<br><sub>The hump of a camel stores fat, not water as many**[ people]**</sub><br>**puzzle** 0.1500<br><sub>The picture on the box shows what the finished puzzle**[ will]**</sub><br>**camel** 0.1465<br><sub>The hump of a camel stores fat, not water as**[ many]**</sub> |

</details>

<details><summary><b>know</b> <sub>token 117 · position 116 · id 1440</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **camel** 0.2256<br><sub>The hump of a camel stores fat, not water as many people**[ think]**</sub><br>**robin** 0.2234 ◦<br><sub>Many people**[ think]**</sub><br>**carrot** 0.2103<br><sub>Underground in the vegetable patch, a carrot grows quietly out of**[ sight]**</sub> | **camel** 0.1485<br><sub>The hump of a camel stores fat, not water as many people**[ think]**</sub><br>**robin** 0.1335 ◦<br><sub>Many people**[ think]**</sub><br>**taxi** 0.1313<br><sub>The driver of a taxi**[ knows]**</sub> |
| L14 | **drum** 0.2630 ◦<br><sub>Long**[ ago]**</sub><br>**train** 0.2630 ◦<br><sub>Long**[ ago]**</sub><br>**canoe** 0.2630 ◦<br><sub>Long**[ ago]**</sub> | **taxi** 0.1749<br><sub>The driver of a taxi**[ knows]**</sub><br>**robin** 0.1299 ◦<br><sub>Many people**[ think]**</sub><br>**taxi** 0.1212<br><sub>The driver of a taxi knows**[ the]**</sub> |
| L21 | **taxi** 0.3682<br><sub>The driver of a taxi**[ knows]**</sub><br>**carrot** 0.3489 ◦<br><sub>Hundreds of years**[ ago]**</sub><br>**tiger** 0.3181<br><sub>Thick forests and grassy swamps in parts of Asia hide the tiger from**[ view]**</sub> | **taxi** 0.2882<br><sub>The driver of a taxi**[ knows]**</sub><br>**watermelon** 0.1880<br><sub>Tapping a watermelon and hearing a hollow thump tells**[ you]**</sub><br>**trampoline** 0.1683 ◦<br><sub>Parents remind**[ kids]**</sub> |
| L27 | **carrot** 0.5012 ◦<br><sub>Hundreds of years**[ ago]**</sub><br>**rocket** 0.4792 ◦<br><sub>With a mighty**[ roar]**</sub><br>**canoe** 0.4786 ◦<br><sub>Long**[ ago]**</sub> | **taxi** 0.2139<br><sub>The driver of a taxi**[ knows]**</sub><br>**koala** 0.2055<br><sub>Each young koala, called a jo**[ey]**</sub><br>**carrot** 0.1915 ◦<br><sub>Hundreds of years**[ ago]**</sub> |

</details>

<details><summary><b>,</b> <sub>token 118 · position 117 · id 11</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **carrot** 0.3887 ◦<br><sub>Hundreds of years ago**[,]**</sub><br>**owl** 0.3806 ◦<br><sub>Deep in the forest**[,]**</sub><br>**koala** 0.3760 ◦<br><sub>Although people call it a bear,**[ the]**</sub> | **trampoline** 0.1847 ◦<br><sub>Parents remind kids**[ that]**</sub><br>**koala** 0.1771 ◦<br><sub>Although people call it a bear,**[ the]**</sub><br>**carrot** 0.1457 ◦<br><sub>Hundreds of years ago**[,]**</sub> |
| L14 | **carrot** 0.3746 ◦<br><sub>Hundreds of years ago**[,]**</sub><br>**train** 0.3611 ◦<br><sub>Long ago**[,]**</sub><br>**drum** 0.3611 ◦<br><sub>Long ago**[,]**</sub> | **carrot** 0.1308 ◦<br><sub>Hundreds of years ago**[,]**</sub><br>**zebra** 0.1238<br><sub>All day long the zebra nibbles grass and keeps an eye out**[ for]**</sub><br>**zebra** 0.1214 ◦<br><sub>Scientists think**[ the]**</sub> |
| L21 | **submarine** 0.3422 ◦<br><sub>At the naval base**[,]**</sub><br>**gorilla** 0.3407 ◦<br><sub>Deep in the misty mountain forests of central Africa**[,]**</sub><br>**airplane** 0.3325 ◦<br><sub>High above the clouds**[,]**</sub> | **gorilla** 0.1321 ◦<br><sub>Deep in the misty mountain forests of central Africa**[,]**</sub><br>**sandcastle** 0.1299<br><sub>Brothers and sisters team up to dig a sandcastle moat**[ before]**</sub><br>**truck** 0.1234 ◦<br><sub>With a loud beep**[,]**</sub> |
| L27 | **truck** 0.4196 ◦<br><sub>With a loud beep**[,]**</sub><br>**owl** 0.4172 ◦<br><sub>Deep in the forest**[,]**</sub><br>**helicopter** 0.4073 ◦<br><sub>On the roof of the hospital**[,]**</sub> | **gorilla** 0.1266 ◦<br><sub>Deep in the misty mountain forests of central Africa**[,]**</sub><br>**submarine** 0.1240 ◦<br><sub>At the naval base**[,]**</sub><br>**owl** 0.1234 ◦<br><sub>Deep in the forest**[,]**</sub> |

</details>

<details><summary><b>␣</b> <sub>token 119 · position 118 · id 220</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **strawberry** 0.3987 ◦<br><sub>At pick-your**[-]**</sub><br>**potato** 0.3889<br><sub>A potato is lumpy and brown with little**[ d]**</sub><br>**submarine** 0.3700<br><sub>Museum visitors can climb inside a real submarine and see its narrow**[ b]**</sub> | **strawberry** 0.2053 ◦<br><sub>At pick-your**[-]**</sub><br>**doll** 0.1928<br><sub>Long before plastic, a doll might be carved from wood or sewn from**[ r]**</sub><br>**potato** 0.1889<br><sub>A potato is lumpy and brown with little**[ d]**</sub> |
| L14 | **airplane** 0.2592<br><sub>Pilots in the cockpit steer the airplane using many buttons and**[ d]**</sub><br>**ambulance** 0.2571<br><sub>An ambulance has flashing red lights and a loud**[ s]**</sub><br>**zebra** 0.2512 ◦<br><sub>On the savanna, a**[ z]**</sub> | **submarine** 0.1290<br><sub>From below the surface, the submarine crew peeks out through a per**[is]**</sub><br>**strawberry** 0.1265 ◦<br><sub>At pick-your**[-]**</sub><br>**tennis** 0.1222<br><sub>A tennis ball is fuzzy, bright yellow-green, and very**[ b]**</sub> |
| L21 | **strawberry** 0.3219 ◦<br><sub>At pick-your**[-]**</sub><br>**golf** 0.3096<br><sub>On a green rolling course, golf players walk from hole**[ to]**</sub><br>**lion** 0.3040 ◦<br><sub>When it roars,**[ a]**</sub> | **strawberry** 0.1496 ◦<br><sub>At pick-your**[-]**</sub><br>**guitar** 0.1366<br><sub>Around the campfire, a guitar is passed from friend**[ to]**</sub><br>**parrot** 0.1330 ◦<br><sub>Two toes point forward and**[ two]**</sub> |
| L27 | **pinwheel** 0.1928<br><sub>Four curled points meet at a pin in the pinwheel center**[.]**</sub><br>**banjo** 0.1669<br><sub>The tight skin on a banjo helps make its sound loud and**[ punch]**</sub><br>**tennis** 0.1666<br><sub>On grass, clay, or hard courts, tennis players hit the ball back**[ and]**</sub> | **pinwheel** 0.1005<br><sub>Four curled points meet at a pin in the pinwheel center**[.]**</sub><br>**ukulele** 0.0949<br><sub>A ukulele is a small, light string instrument with**[ just]**</sub><br>**ukulele** 0.0829<br><sub>A ukulele is a small, light string instrument**[ with]**</sub> |

</details>

<details open><summary><b>004</b> <sub>token 120 · position 119 · id 8759</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **robot** 0.3148 ●<br><sub>On distant planets, a**[ robot]**</sub><br>**flute** 0.3135 ◦<br><sub>On quiet mountain hillsides,**[ she]**</sub><br>**zebra** 0.3040<br><sub>In picture books, the zebra**[ is]**</sub> | **trumpet** 0.1178<br><sub>Three piston valves on the trumpet are pressed down by**[ three]**</sub><br>**flute** 0.1173 ◦<br><sub>On quiet mountain hillsides,**[ she]**</sub><br>**pinwheel** 0.1170 ◦<br><sub>Four curled points meet at a pin in the**[ pin]**</sub> |
| L14 | **yo-yo** 0.2523 ◦<br><sub>Astronaut**[s]**</sub><br>**submarine** 0.2294<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**tiger** 0.2280<br><sub>The large paws of a tiger hide sharp claws that**[ it]**</sub> | **yo-yo** 0.1082 ◦<br><sub>Astronaut**[s]**</sub><br>**helicopter** 0.1020 ◦<br><sub>Unlike most aircraft,**[ a]**</sub><br>**yo-yo** 0.0963 ●<br><sub>Flicking the wrist sends the yo-y**[o]**</sub> |
| L21 | **submarine** 0.2535<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**gorilla** 0.2223<br><sub>Deep in the misty mountain forests of central Africa, a gorilla**[ family]**</sub><br>**lemon** 0.2204 ◦<br><sub>Sailors long**[ ago]**</sub> | **submarine** 0.1333<br><sub>From below the surface, the submarine**[ crew]**</sub><br>**watermelon** 0.1270<br><sub>Tapping a watermelon and hearing a hollow thump tells you**[ it]**</sub><br>**submarine** 0.1192<br><sub>Deep below the ocean waves, a submarine travels quietly through the dark**[.]**</sub> |
| L27 | **parrot** 0.3203<br><sub>In pirate stories, a parrot often sits on the**[ captain]**</sub><br>**violin** 0.3064<br><sub>Tucked under the chin, the violin rests on the**[ player]**</sub><br>**watermelon** 0.3025<br><sub>Tapping a watermelon and hearing a hollow thump tells you**[ it]**</sub> | **watermelon** 0.1381<br><sub>Tapping a watermelon and hearing a hollow thump tells you**[ it]**</sub><br>**violin** 0.1307<br><sub>Some old violin makers in Italy built instruments**[ that]**</sub><br>**submarine** 0.1304<br><sub>From below the surface, the submarine**[ crew]**</sub> |

</details>

<details><summary><b>had</b> <sub>token 121 · position 120 · id 1047</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **ostrich** 0.4334<br><sub>An ostrich**[ has]**</sub><br>**elephant** 0.4297<br><sub>An elephant**[ has]**</sub><br>**gorilla** 0.4286<br><sub>A gorilla**[ has]**</sub> | **yo-yo** 0.2155 ◦<br><sub>Astronauts**[ have]**</sub><br>**zebra** 0.2041<br><sub>No two animals share the same stripes, and each zebra**[ has]**</sub><br>**grape** 0.2032<br><sub>A raisin is simply a grape that**[ has]**</sub> |
| L14 | **yo-yo** 0.3887 ◦<br><sub>Astronauts**[ have]**</sub><br>**eagle** 0.3574<br><sub>The bald eagle**[ has]**</sub><br>**bed** 0.3549 ◦<br><sub>Upstairs, each child**[ has]**</sub> | **yo-yo** 0.2233 ◦<br><sub>Astronauts**[ have]**</sub><br>**ambulance** 0.1851<br><sub>An ambulance**[ has]**</sub><br>**gorilla** 0.1736 ◦<br><sub>Scientists**[ have]**</sub> |
| L21 | **yo-yo** 0.3387 ◦<br><sub>Astronauts**[ have]**</sub><br>**skiing** 0.3224 ◦<br><sub>Travelers in the far north**[ have]**</sub><br>**taxi** 0.2998<br><sub>In London, a black taxi**[ has]**</sub> | **yo-yo** 0.2423 ◦<br><sub>Astronauts**[ have]**</sub><br>**skiing** 0.2261 ◦<br><sub>Travelers in the far north**[ have]**</sub><br>**gorilla** 0.2137 ◦<br><sub>Scientists**[ have]**</sub> |
| L27 | **yo-yo** 0.3428 ◦<br><sub>Astronauts**[ have]**</sub><br>**skiing** 0.3263 ◦<br><sub>Travelers in the far north**[ have]**</sub><br>**gorilla** 0.3161 ◦<br><sub>Scientists**[ have]**</sub> | **yo-yo** 0.2373 ◦<br><sub>Astronauts**[ have]**</sub><br>**skiing** 0.2145 ◦<br><sub>Travelers in the far north**[ have]**</sub><br>**gorilla** 0.2133 ◦<br><sub>Scientists**[ have]**</sub> |

</details>

<details><summary><b>a</b> <sub>token 122 · position 121 · id 264</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **eagle** 0.6010<br><sub>The bald eagle has**[ a]**</sub><br>**duck** 0.5335<br><sub>A duck has**[ a]**</sub><br>**duck** 0.5277<br><sub>The male duck often has**[ a]**</sub> | **eagle** 0.3616<br><sub>The bald eagle has**[ a]**</sub><br>**duck** 0.2612<br><sub>A duck has**[ a]**</sub><br>**robin** 0.2593<br><sub>A robin has**[ a]**</sub> |
| L14 | **eagle** 0.4754<br><sub>The bald eagle has**[ a]**</sub><br>**duck** 0.4458<br><sub>The male duck often has**[ a]**</sub><br>**robin** 0.4362<br><sub>A robin has**[ a]**</sub> | **eagle** 0.2293<br><sub>The bald eagle has**[ a]**</sub><br>**robin** 0.1936<br><sub>A robin has**[ a]**</sub><br>**duck** 0.1633<br><sub>A duck has**[ a]**</sub> |
| L21 | **peach** 0.3606<br><sub>An old Japanese tale tells of a peach that held**[ a]**</sub><br>**harmonica** 0.3377 ◦<br><sub>An astronaut once carried**[ a]**</sub><br>**ambulance** 0.3111<br><sub>Inside every ambulance are bandages, oxygen tanks, and**[ a]**</sub> | **peach** 0.1518<br><sub>An old Japanese tale tells of a peach that held**[ a]**</sub><br>**harmonica** 0.1440 ◦<br><sub>An astronaut once carried**[ a]**</sub><br>**shelf** 0.1341 ◦<br><sub>Dad needed**[ a]**</sub> |
| L27 | **peach** 0.3248<br><sub>An old Japanese tale tells of a peach that held**[ a]**</sub><br>**harmonica** 0.2977 ◦<br><sub>An astronaut once carried**[ a]**</sub><br>**potato** 0.2960 ◦<br><sub>Deep in the dirt,**[ a]**</sub> | **peach** 0.1247<br><sub>An old Japanese tale tells of a peach that held**[ a]**</sub><br>**harmonica** 0.1157 ◦<br><sub>An astronaut once carried**[ a]**</sub><br>**shelf** 0.1137 ◦<br><sub>Dad needed**[ a]**</sub> |

</details>

<details><summary><b>surprise</b> <sub>token 123 · position 122 · id 13051</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **panda** 0.3307<br><sub>Each wrist of a panda has a**[ special]**</sub><br>**yo-yo** 0.3127<br><sub>Dad dusts off his old yo-yo and shows everyone a**[ trick]**</sub><br>**motorcycle** 0.2773<br><sub>A motorcycle with a sidecar has a small**[ extra]**</sub> | **yo-yo** 0.1963<br><sub>Dad dusts off his old yo-yo and shows everyone a**[ trick]**</sub><br>**panda** 0.1751<br><sub>Each wrist of a panda has a**[ special]**</sub><br>**motorcycle** 0.1358<br><sub>A motorcycle with a sidecar has a small**[ extra]**</sub> |
| L14 | **panda** 0.3303<br><sub>Each wrist of a panda has a**[ special]**</sub><br>**yo-yo** 0.3198<br><sub>Dad dusts off his old yo-yo and shows everyone a**[ trick]**</sub><br>**yo-yo** 0.2988<br><sub>At contests in Japan, the best yo-yo players perform**[ amazing]**</sub> | **surfing** 0.1689 ◦<br><sub>**[Sur]**</sub><br>**yo-yo** 0.1338<br><sub>Dad dusts off his old yo-yo and shows everyone a**[ trick]**</sub><br>**pinwheel** 0.1323 ◦<br><sub>Toddlers squeal with**[ delight]**</sub> |
| L21 | **dominoes** 0.2308<br><sub>In many homes, a box of dominoes**[ waits]**</sub><br>**puzzle** 0.2280<br><sub>In the newspaper, a crossword puzzle**[ waits]**</sub><br>**piano** 0.2194<br><sub>On a concert stage, the shiny black piano**[ waits]**</sub> | **dominoes** 0.1711<br><sub>In many homes, a box of dominoes waits**[ in]**</sub><br>**dominoes** 0.1623<br><sub>In many homes, a box of dominoes**[ waits]**</sub><br>**puzzle** 0.1523<br><sub>In the newspaper, a crossword puzzle**[ waits]**</sub> |
| L27 | **bicycle** 0.2558<br><sub>Learning to ride a bicycle is a proud**[ moment]**</sub><br>**puzzle** 0.2555 ●<br><sub>The biggest**[ puzzle]**</sub><br>**zebra** 0.2553 ◦<br><sub>When it senses**[ trouble]**</sub> | **zebra** 0.1342 ◦<br><sub>When it senses**[ trouble]**</sub><br>**zebra** 0.1318<br><sub>All day long the zebra nibbles grass and keeps an eye out for**[ danger]**</sub><br>**yo-yo** 0.1297<br><sub>Dad dusts off his old yo-yo and shows everyone a**[ trick]**</sub> |

</details>

<details><summary><b>waiting</b> <sub>token 124 · position 123 · id 8748</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **puzzle** 0.5194<br><sub>In the newspaper, a crossword puzzle**[ waits]**</sub><br>**table** 0.4881<br><sub>Out in the garden, a picnic table**[ waits]**</sub><br>**dominoes** 0.4868<br><sub>In many homes, a box of dominoes**[ waits]**</sub> | **puzzle** 0.4470<br><sub>In the newspaper, a crossword puzzle**[ waits]**</sub><br>**dominoes** 0.3980<br><sub>In many homes, a box of dominoes**[ waits]**</sub><br>**table** 0.3964<br><sub>Out in the garden, a picnic table**[ waits]**</sub> |
| L14 | **table** 0.4317<br><sub>Out in the garden, a picnic table**[ waits]**</sub><br>**rocket** 0.4266<br><sub>At the launch pad, a rocket stands upright,**[ waiting]**</sub><br>**puzzle** 0.4098<br><sub>In the newspaper, a crossword puzzle**[ waits]**</sub> | **table** 0.2850<br><sub>Out in the garden, a picnic table**[ waits]**</sub><br>**airplane** 0.2677<br><sub>At the airport, an airplane**[ waits]**</sub><br>**rocket** 0.2595<br><sub>At the launch pad, a rocket stands upright,**[ waiting]**</sub> |
| L21 | **puzzle** 0.5126<br><sub>In the newspaper, a crossword puzzle**[ waits]**</sub><br>**piano** 0.4495<br><sub>On a concert stage, the shiny black piano**[ waits]**</sub><br>**table** 0.4385<br><sub>Out in the garden, a picnic table**[ waits]**</sub> | **puzzle** 0.4208<br><sub>In the newspaper, a crossword puzzle**[ waits]**</sub><br>**piano** 0.3376<br><sub>On a concert stage, the shiny black piano**[ waits]**</sub><br>**table** 0.3353<br><sub>Out in the garden, a picnic table**[ waits]**</sub> |
| L27 | **puzzle** 0.4820<br><sub>In the newspaper, a crossword puzzle**[ waits]**</sub><br>**rocket** 0.4601<br><sub>At the launch pad, a rocket stands upright,**[ waiting]**</sub><br>**dominoes** 0.4409<br><sub>In many homes, a box of dominoes**[ waits]**</sub> | **puzzle** 0.2976<br><sub>In the newspaper, a crossword puzzle**[ waits]**</sub><br>**dominoes** 0.2317<br><sub>In many homes, a box of dominoes**[ waits]**</sub><br>**airplane** 0.2316<br><sub>At the airport, an airplane**[ waits]**</sub> |

</details>

<details><summary><b>for</b> <sub>token 125 · position 124 · id 369</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **ambulance** 0.5081<br><sub>At the fire station, an ambulance waits ready**[ for]**</sub><br>**rocket** 0.4994<br><sub>At the launch pad, a rocket stands upright, waiting**[ for]**</sub><br>**truck** 0.4875<br><sub>Near the building site, a dump truck waits**[ for]**</sub> | **ambulance** 0.4008<br><sub>At the fire station, an ambulance waits ready**[ for]**</sub><br>**truck** 0.3822<br><sub>Near the building site, a dump truck waits**[ for]**</sub><br>**rocket** 0.3809<br><sub>At the launch pad, a rocket stands upright, waiting**[ for]**</sub> |
| L14 | **bicycle** 0.3805<br><sub>Learning to ride a bicycle is a proud moment**[ for]**</sub><br>**rocket** 0.3751<br><sub>At the launch pad, a rocket stands upright, waiting**[ for]**</sub><br>**monkey** 0.3661<br><sub>Little ones laugh as the monkey makes funny faces back**[ at]**</sub> | **bicycle** 0.2366<br><sub>Learning to ride a bicycle is a proud moment**[ for]**</sub><br>**truck** 0.2102<br><sub>Near the building site, a dump truck waits**[ for]**</sub><br>**monkey** 0.2077<br><sub>Little ones laugh as the monkey makes funny faces back**[ at]**</sub> |
| L21 | **owl** 0.4692<br><sub>An owl hoots softly from the treetops to call**[ to]**</sub><br>**peach** 0.4388<br><sub>Grandma bakes a warm peach cobbler**[ for]**</sub><br>**monkey** 0.4314<br><sub>Little ones laugh as the monkey makes funny faces back**[ at]**</sub> | **peach** 0.2150<br><sub>Grandma bakes a warm peach cobbler**[ for]**</sub><br>**owl** 0.2086<br><sub>An owl hoots softly from the treetops to call**[ to]**</sub><br>**monkey** 0.1909<br><sub>Little ones laugh as the monkey makes funny faces back**[ at]**</sub> |
| L27 | **monkey** 0.5347<br><sub>Little ones laugh as the monkey makes funny faces back**[ at]**</sub><br>**owl** 0.5333<br><sub>An owl hoots softly from the treetops to call**[ to]**</sub><br>**cucumber** 0.5002<br><sub>The inside of a cucumber can feel cooler than the air**[ around]**</sub> | **monkey** 0.2110<br><sub>Little ones laugh as the monkey makes funny faces back**[ at]**</sub><br>**owl** 0.1964<br><sub>An owl hoots softly from the treetops to call**[ to]**</sub><br>**submarine** 0.1757 ◦<br><sub>At the naval base**[,]**</sub> |

</details>

<details><summary><b>me</b> <sub>token 126 · position 125 · id 757</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **monkey** 0.3592<br><sub>Little ones laugh as the monkey makes funny faces back at**[ them]**</sub><br>**pumpkin** 0.3424<br><sub>On front porches in October, a pumpkin often greets**[ visitors]**</sub><br>**taxi** 0.3318<br><sub>When someone waves from the curb, the taxi pulls over to pick**[ them]**</sub> | **monkey** 0.2340<br><sub>Little ones laugh as the monkey makes funny faces back at**[ them]**</sub><br>**koala** 0.1962<br><sub>Souvenir shops sell a little koala toy that clings to**[ your]**</sub><br>**skiing** 0.1945 ◦<br><sub>Turning the ski tips together slows**[ you]**</sub> |
| L14 | **robin** 0.3505<br><sub>Gardeners smile when a friendly robin follows**[ them]**</sub><br>**monkey** 0.3206<br><sub>Little ones laugh as the monkey makes funny faces back at**[ them]**</sub><br>**owl** 0.3026<br><sub>An owl hoots softly from the treetops to call to its**[ mate]**</sub> | **robin** 0.2213<br><sub>Gardeners smile when a friendly robin follows**[ them]**</sub><br>**monkey** 0.1913<br><sub>Little ones laugh as the monkey makes funny faces back at**[ them]**</sub><br>**watermelon** 0.1615<br><sub>A cold watermelon slice drips sweet juice down**[ your]**</sub> |
| L21 | **chess** 0.3419<br><sub>At big tournaments, chess players sit silently with a ticking clock beside**[ them]**</sub><br>**puzzle** 0.3414<br><sub>In the newspaper, a crossword puzzle**[ waits]**</sub><br>**owl** 0.3275<br><sub>An owl hoots softly from the treetops to call to its**[ mate]**</sub> | **owl** 0.1664<br><sub>An owl hoots softly from the treetops to call to its**[ mate]**</sub><br>**puzzle** 0.1577<br><sub>In the newspaper, a crossword puzzle**[ waits]**</sub><br>**bicycle** 0.1560<br><sub>Learning to ride a bicycle is a proud moment for many**[ children]**</sub> |
| L27 | **motorcycle** 0.4087<br><sub>Shiny chrome pipes and a roaring engine make a motorcycle easy to**[ spot]**</sub><br>**owl** 0.3861<br><sub>An owl hoots softly from the treetops to call to its**[ mate]**</sub><br>**giraffe** 0.3705<br><sub>With its very long neck and brown patches, the giraffe stands out**[ easily]**</sub> | **motorcycle** 0.1681<br><sub>Shiny chrome pipes and a roaring engine make a motorcycle easy to**[ spot]**</sub><br>**owl** 0.1501<br><sub>An owl hoots softly from the treetops to call to its**[ mate]**</sub><br>**puzzle** 0.1309<br><sub>The picture on the box shows what the finished puzzle will look**[ like]**</sub> |

</details>

<details><summary><b>-</b> <sub>token 127 · position 126 · id 482</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **violin** 0.3086<br><sub>As the bow glides across its strings, the violin sings a sweet note**[.]**</sub><br>**submarine** 0.3014 ◦<br><sub>Deep below the ocean waves,**[ a]**</sub><br>**yo-yo** 0.2959<br><sub>Dad dusts off his old yo-yo and shows everyone a trick from his childhood**[.]**</sub> | **doll** 0.1388<br><sub>A nesting doll opens up to**[ reveal]**</sub><br>**yo-yo** 0.1326<br><sub>Dad dusts off his old yo-yo and shows everyone a trick from his childhood**[.]**</sub><br>**seesaw** 0.1214<br><sub>A seesaw works like a lever,**[ the]**</sub> |
| L14 | **rocket** 0.2627<br><sub>With a mighty roar, the rocket blasts off**[ and]**</sub><br>**rocket** 0.2591 ◦<br><sub>Far above the sky,**[ a]**</sub><br>**yo-yo** 0.2584<br><sub>Dad dusts off his old yo-yo and shows everyone a trick from his childhood**[.]**</sub> | **yo-yo** 0.1042<br><sub>Dad dusts off his old yo-yo and shows everyone a trick from his childhood**[.]**</sub><br>**marbles** 0.1036<br><sub>Friends trade marbles at recess, swapping cat's**[-]**</sub><br>**strawberry** 0.1030 ◦<br><sub>At pick-your**[-]**</sub> |
| L21 | **truck** 0.3123 ◦<br><sub>With a loud beep**[,]**</sub><br>**carrot** 0.3093<br><sub>A raw carrot crunches loudly,**[ while]**</sub><br>**lemon** 0.3016 ◦<br><sub>On the kitchen counter**[,]**</sub> | **tiger** 0.1224<br><sub>The large paws of a tiger**[ hide]**</sub><br>**swan** 0.1141<br><sub>Snowy white feathers cover the swan,**[ and]**</sub><br>**karate** 0.1140 ◦<br><sub>Strong kicks, quick blocks,**[ and]**</sub> |
| L27 | **truck** 0.3878 ◦<br><sub>With a loud beep**[,]**</sub><br>**owl** 0.3771 ◦<br><sub>Deep in the forest**[,]**</sub><br>**helicopter** 0.3764 ◦<br><sub>On the roof of the hospital**[,]**</sub> | **gorilla** 0.1307 ◦<br><sub>Deep in the misty mountain forests of central Africa**[,]**</sub><br>**owl** 0.1224 ◦<br><sub>Deep in the forest**[,]**</sub><br>**harmonica** 0.1215 ◦<br><sub>An astronaut once**[ carried]**</sub> |

</details>

<details><summary><b>a</b> <sub>token 128 · position 127 · id 264</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **ambulance** 0.5586<br><sub>Inside every ambulance are bandages, oxygen tanks, and**[ a]**</sub><br>**flute** 0.5518 ◦<br><sub>One of the oldest instruments ever found is**[ a]**</sub><br>**submarine** 0.5511 ◦<br><sub>Deep below the ocean waves,**[ a]**</sub> | **flute** 0.2362 ◦<br><sub>One of the oldest instruments ever found is**[ a]**</sub><br>**ambulance** 0.1661<br><sub>Inside every ambulance are bandages, oxygen tanks, and**[ a]**</sub><br>**pinwheel** 0.1637<br><sub>Kids make a pinwheel in art class with paper,**[ a]**</sub> |
| L14 | **submarine** 0.4397 ◦<br><sub>Deep below the ocean waves,**[ a]**</sub><br>**rocket** 0.4361 ◦<br><sub>Far above the sky,**[ a]**</sub><br>**gorilla** 0.4278 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub> | **yo-yo** 0.1194<br><sub>Dad dusts off his old yo-yo and shows everyone**[ a]**</sub><br>**helicopter** 0.1158<br><sub>On the roof of the hospital, a helicopter lands on**[ a]**</sub><br>**flute** 0.1157 ◦<br><sub>One of the oldest instruments ever found is**[ a]**</sub> |
| L21 | **harmonica** 0.4418 ◦<br><sub>An astronaut once carried**[ a]**</sub><br>**submarine** 0.4241 ◦<br><sub>At the naval base,**[ a]**</sub><br>**lamp** 0.4232 ◦<br><sub>On the desk,**[ a]**</sub> | **apple** 0.1811 ◦<br><sub>Students once gave their teacher**[ a]**</sub><br>**harmonica** 0.1740 ◦<br><sub>An astronaut once carried**[ a]**</sub><br>**gorilla** 0.1445 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub> |
| L27 | **harmonica** 0.3568 ◦<br><sub>An astronaut once carried**[ a]**</sub><br>**submarine** 0.3505 ◦<br><sub>At the naval base,**[ a]**</sub><br>**kite** 0.3486 ◦<br><sub>Weather scientists once sent**[ a]**</sub> | **harmonica** 0.1651 ◦<br><sub>An astronaut once carried**[ a]**</sub><br>**apple** 0.1416 ◦<br><sub>Students once gave their teacher**[ a]**</sub><br>**kite** 0.1387 ◦<br><sub>Weather scientists once sent**[ a]**</sub> |

</details>

<details><summary><b>trait</b> <sub>token 129 · position 128 · id 18027</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **badminton** 0.2807 ◦<br><sub>Cousins laugh while chasing the**[ bad]**</sub><br>**swan** 0.2707 ◦<br><sub>In city parks, a**[ sw]**</sub><br>**baseball** 0.2686 ◦<br><sub>Fans hold out gloves hoping to catch a**[ foul]**</sub> | **violin** 0.1470 ●<br><sub>On a busy city sidewalk, a**[ violin]**</sub><br>**badminton** 0.1386 ◦<br><sub>Cousins laugh while chasing the**[ bad]**</sub><br>**balloon** 0.1359 ◦<br><sub>Little ones giggle and chase a**[ runaway]**</sub> |
| L14 | **eagle** 0.3205<br><sub>An eagle has broad wings, sharp**[ tal]**</sub><br>**doll** 0.3158 ◦<br><sub>Grandmothers often pass down a**[ tre]**</sub><br>**trampoline** 0.3112 ◦<br><sub>A**[ tr]**</sub> | **balloon** 0.1560<br><sub>A helium balloon slowly shrinks because the tiny gas bits**[ leak]**</sub><br>**dominoes** 0.1532<br><sub>Standing dominoes in a long winding row lets one tap**[ topp]**</sub><br>**canoe** 0.1397<br><sub>A canoe can**[ tip]**</sub> |
| L21 | **zebra** 0.3712 ◦<br><sub>When it senses**[ trouble]**</sub><br>**trampoline** 0.3266 ◦<br><sub>A**[ tr]**</sub><br>**chess** 0.3101 ◦<br><sub>Tr**[apping]**</sub> | **zebra** 0.2315 ◦<br><sub>When it senses**[ trouble]**</sub><br>**doll** 0.2223 ◦<br><sub>Grandmothers often pass down a**[ tre]**</sub><br>**trampoline** 0.1689 ◦<br><sub>A**[ tr]**</sub> |
| L27 | **saxophone** 0.3441<br><sub>A saxophone player bends notes to make them sound soft and**[ dream]**</sub><br>**panda** 0.3385<br><sub>The round face and small ears make the panda look like a**[ ted]**</sub><br>**zebra** 0.3357 ◦<br><sub>When it senses**[ trouble]**</sub> | **zebra** 0.1651 ◦<br><sub>When it senses**[ trouble]**</sub><br>**doll** 0.1365 ◦<br><sub>Grandmothers often pass down a**[ tre]**</sub><br>**zebra** 0.1270<br><sub>All day long the zebra nibbles grass and keeps an eye out for**[ danger]**</sub> |

</details>

<details><summary><b>or</b> <sub>token 130 · position 129 · id 269</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **archery** 0.3237 ◦<br><sub>In old legends,**[ heroes]**</sub><br>**basketball** 0.3179<br><sub>Fans leap up when a basketball**[ star]**</sub><br>**robot** 0.3156 ●<br><sub>On distant planets, a**[ robot]**</sub> | **monkey** 0.1769<br><sub>In many cartoons, a cheeky monkey**[ steals]**</sub><br>**balloon** 0.1635 ◦<br><sub>Little ones giggle and chase a**[ runaway]**</sub><br>**badminton** 0.1441 ◦<br><sub>Cousins laugh while chasing the**[ bad]**</sub> |
| L14 | **zebra** 0.3219 ◦<br><sub>When it senses**[ trouble]**</sub><br>**zebra** 0.3197<br><sub>All day long the zebra nibbles grass and keeps an eye out for**[ danger]**</sub><br>**archery** 0.3171 ◦<br><sub>In old legends,**[ heroes]**</sub> | **zebra** 0.1338<br><sub>All day long the zebra nibbles grass and keeps an eye out for**[ danger]**</sub><br>**balloon** 0.1331<br><sub>A helium balloon slowly shrinks because the tiny gas bits**[ leak]**</sub><br>**baseball** 0.1170 ◦<br><sub>Fans hold out gloves hoping to catch a**[ foul]**</sub> |
| L21 | **zebra** 0.2418 ◦<br><sub>When it senses**[ trouble]**</sub><br>**zebra** 0.2369<br><sub>All day long the zebra nibbles grass and keeps an eye out for**[ danger]**</sub><br>**swan** 0.2368<br><sub>In a famous ballet, every swan is played by a**[ dancer]**</sub> | **zebra** 0.1777 ◦<br><sub>When it senses**[ trouble]**</sub><br>**zebra** 0.1767<br><sub>All day long the zebra nibbles grass and keeps an eye out for**[ danger]**</sub><br>**saxophone** 0.1532 ◦<br><sub>School bands often need**[ someone]**</sub> |
| L27 | **peach** 0.3087<br><sub>An old Japanese tale tells of a peach that held a tiny baby**[ boy]**</sub><br>**eagle** 0.2851<br><sub>From far up in the sky, an eagle can spot a tiny**[ rabbit]**</sub><br>**zebra** 0.2572<br><sub>All day long the zebra nibbles grass and keeps an eye out for**[ danger]**</sub> | **zebra** 0.1956<br><sub>All day long the zebra nibbles grass and keeps an eye out for**[ danger]**</sub><br>**peach** 0.1711<br><sub>An old Japanese tale tells of a peach that held a tiny baby**[ boy]**</sub><br>**skiing** 0.1472<br><sub>Beginners learn skiing on gentle bunny slopes with friendly**[ instructors]**</sub> |

</details>

<details><summary><b>within</b> <sub>token 131 · position 130 · id 2949</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **hockey** 0.3209 ◦<br><sub>**[Within]**</sub><br>**whistle** 0.3110 ◦<br><sub>A tiny ball rattles**[ inside]**</sub><br>**zebra** 0.3096<br><sub>A baby zebra can stand up and walk**[ within]**</sub> | **hockey** 0.2492 ◦<br><sub>**[Within]**</sub><br>**zebra** 0.1905<br><sub>A baby zebra can stand up and walk**[ within]**</sub><br>**hockey** 0.1587 ◦<br><sub>Within**[ the]**</sub> |
| L14 | **hockey** 0.3650 ◦<br><sub>**[Within]**</sub><br>**zebra** 0.3397<br><sub>A baby zebra can stand up and walk**[ within]**</sub><br>**whistle** 0.3113 ◦<br><sub>A tiny ball rattles**[ inside]**</sub> | **hockey** 0.3640 ◦<br><sub>**[Within]**</sub><br>**zebra** 0.2514<br><sub>A baby zebra can stand up and walk**[ within]**</sub><br>**hockey** 0.2289 ◦<br><sub>Within**[ the]**</sub> |
| L21 | **hockey** 0.3208 ◦<br><sub>**[Within]**</sub><br>**zebra** 0.2567<br><sub>A baby zebra can stand up and walk**[ within]**</sub><br>**whistle** 0.2501 ◦<br><sub>A tiny ball rattles**[ inside]**</sub> | **hockey** 0.3301 ◦<br><sub>**[Within]**</sub><br>**hockey** 0.2001 ◦<br><sub>Within**[ the]**</sub><br>**zebra** 0.1762<br><sub>A baby zebra can stand up and walk**[ within]**</sub> |
| L27 | **submarine** 0.3264 ◦<br><sub>Deep**[ below]**</sub><br>**hockey** 0.3245 ◦<br><sub>**[Within]**</sub><br>**tiger** 0.3193<br><sub>A tiger moves quietly**[ through]**</sub> | **hockey** 0.2210 ◦<br><sub>**[Within]**</sub><br>**hockey** 0.1390 ◦<br><sub>Within**[ the]**</sub><br>**taxi** 0.1244 ◦<br><sub>Inside**[ the]**</sub> |

</details>

<details><summary><b>our</b> <sub>token 132 · position 131 · id 1057</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **flute** 0.3755<br><sub>On quiet mountain hillsides, shepherds once played a wooden flute to**[ their]**</sub><br>**doll** 0.3745<br><sub>Grandmothers often pass down a treasured doll to**[ their]**</sub><br>**corn** 0.3626 ◦<br><sub>In autumn, some farms cut a giant maze through**[ their]**</sub> | **flute** 0.1982<br><sub>On quiet mountain hillsides, shepherds once played a wooden flute to**[ their]**</sub><br>**doll** 0.1973<br><sub>Grandmothers often pass down a treasured doll to**[ their]**</sub><br>**koala** 0.1852<br><sub>Souvenir shops sell a little koala toy that clings to**[ your]**</sub> |
| L14 | **owl** 0.3821<br><sub>An owl hoots softly from the treetops to call to**[ its]**</sub><br>**corn** 0.3535 ◦<br><sub>In autumn, some farms cut a giant maze through**[ their]**</sub><br>**monkey** 0.3489<br><sub>Nimble hands and a curious face help a monkey explore**[ its]**</sub> | **watermelon** 0.1867<br><sub>A cold watermelon slice drips sweet juice down**[ your]**</sub><br>**owl** 0.1759<br><sub>An owl hoots softly from the treetops to call to**[ its]**</sub><br>**peach** 0.1694<br><sub>Biting into a ripe peach sends sweet juice running down**[ your]**</sub> |
| L21 | **owl** 0.3324<br><sub>An owl hoots softly from the treetops to call to**[ its]**</sub><br>**monkey** 0.3153<br><sub>Nimble hands and a curious face help a monkey explore**[ its]**</sub><br>**bed** 0.3145<br><sub>Upstairs, each child has a bed in a room of**[ their]**</sub> | **owl** 0.2098<br><sub>An owl hoots softly from the treetops to call to**[ its]**</sub><br>**lion** 0.2023 ◦<br><sub>Inside**[ its]**</sub><br>**hockey** 0.1960 ◦<br><sub>Within**[ the]**</sub> |
| L27 | **bed** 0.3329<br><sub>Upstairs, each child has a bed in a room of**[ their]**</sub><br>**gorilla** 0.3005<br><sub>Like people, every gorilla has**[ its]**</sub><br>**owl** 0.2872<br><sub>An owl hoots softly from the treetops to call to**[ its]**</sub> | **bed** 0.1610<br><sub>Upstairs, each child has a bed in a room of**[ their]**</sub><br>**lion** 0.1438 ◦<br><sub>Inside**[ its]**</sub><br>**gorilla** 0.1418 ◦<br><sub>Deep in the misty mountain forests of central Africa,**[ a]**</sub> |

</details>

<details><summary><b>own</b> <sub>token 133 · position 132 · id 1866</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **elephant** 0.3885<br><sub>A baby elephant sometimes sucks its**[ own]**</sub><br>**gorilla** 0.3113<br><sub>Like people, every gorilla has its**[ own]**</sub><br>**cello** 0.3055<br><sub>Traveling players often buy the cello its**[ own]**</sub> | **elephant** 0.3271<br><sub>A baby elephant sometimes sucks its**[ own]**</sub><br>**cello** 0.2295<br><sub>Traveling players often buy the cello its**[ own]**</sub><br>**gorilla** 0.2082<br><sub>Like people, every gorilla has its**[ own]**</sub> |
| L14 | **elephant** 0.3913<br><sub>A baby elephant sometimes sucks its**[ own]**</sub><br>**gorilla** 0.3553<br><sub>Like people, every gorilla has its**[ own]**</sub><br>**cello** 0.3256<br><sub>Traveling players often buy the cello its**[ own]**</sub> | **elephant** 0.3383<br><sub>A baby elephant sometimes sucks its**[ own]**</sub><br>**gorilla** 0.2446<br><sub>Like people, every gorilla has its**[ own]**</sub><br>**cello** 0.2392<br><sub>Traveling players often buy the cello its**[ own]**</sub> |
| L21 | **table** 0.3901<br><sub>In the dining room, a long table seats the**[ whole]**</sub><br>**drum** 0.3794<br><sub>A drum keeps the beat so the**[ whole]**</sub><br>**drum** 0.3408<br><sub>Long ago, the sound of a drum carried news between far**[away]**</sub> | **table** 0.2673<br><sub>In the dining room, a long table seats the**[ whole]**</sub><br>**drum** 0.2215<br><sub>A drum keeps the beat so the**[ whole]**</sub><br>**hockey** 0.2158 ◦<br><sub>Within**[ the]**</sub> |
| L27 | **table** 0.3286<br><sub>In the dining room, a long table seats the**[ whole]**</sub><br>**drum** 0.3119<br><sub>A drum keeps the beat so the**[ whole]**</sub><br>**ambulance** 0.2918 ◦<br><sub>Outside**[ the]**</sub> | **table** 0.2003<br><sub>In the dining room, a long table seats the**[ whole]**</sub><br>**drum** 0.1833<br><sub>A drum keeps the beat so the**[ whole]**</sub><br>**taxi** 0.1787 ◦<br><sub>Inside**[ the]**</sub> |

</details>

<details><summary><b>ranks</b> <sub>token 134 · position 133 · id 21467</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **baseball** 0.3201<br><sub>Fans hold out gloves hoping to catch a foul baseball in the**[ stands]**</sub><br>**parrot** 0.3024<br><sub>A clever parrot can copy words and sounds it hears around the**[ house]**</sub><br>**drum** 0.2894<br><sub>Long ago, the sound of a drum carried news between faraway**[ villages]**</sub> | **baseball** 0.1403<br><sub>Fans hold out gloves hoping to catch a foul baseball in the**[ stands]**</sub><br>**flute** 0.1338 ◦<br><sub>Among the woodwinds**[,]**</sub><br>**elephant** 0.1252<br><sub>A baby elephant sometimes sucks its**[ own]**</sub> |
| L14 | **baseball** 0.2579<br><sub>Fans hold out gloves hoping to catch a foul baseball in the**[ stands]**</sub><br>**owl** 0.2473<br><sub>Barns on quiet farms often shelter an owl high in the raft**[ers]**</sub><br>**owl** 0.2443<br><sub>An owl hoots softly from the treet**[ops]**</sub> | **monkey** 0.1142<br><sub>Friends groom each other, and a monkey will pick bits from a friend's**[ fur]**</sub><br>**helicopter** 0.1055<br><sub>Unlike most aircraft, a helicopter can fly straight up and hover in**[ place]**</sub><br>**airplane** 0.0975<br><sub>An airplane has two long wings, a tail, and rows**[ of]**</sub> |
| L21 | **potato** 0.3262<br><sub>A forgotten potato in the**[ cupboard]**</sub><br>**owl** 0.3194<br><sub>Barns on quiet farms often shelter an owl high in the raft**[ers]**</sub><br>**puzzle** 0.3183<br><sub>In the newspaper, a crossword puzzle waits with empty**[ squares]**</sub> | **panda** 0.1365<br><sub>High in the misty mountains of China, a panda ro**[ams]**</sub><br>**puzzle** 0.1310<br><sub>In the newspaper, a crossword puzzle waits with empty**[ squares]**</sub><br>**potato** 0.1306<br><sub>A forgotten potato in the**[ cupboard]**</sub> |
| L27 | **chess** 0.3639<br><sub>At big tournaments, chess players sit silently with a ticking clock beside**[ them]**</sub><br>**dominoes** 0.3536<br><sub>In many homes, a box of dominoes waits in the game**[ cupboard]**</sub><br>**carrot** 0.3387<br><sub>Underground in the vegetable patch, a carrot grows quietly out of**[ sight]**</sub> | **dominoes** 0.1320<br><sub>In many homes, a box of dominoes waits in the game**[ cupboard]**</sub><br>**skiing** 0.1289<br><sub>Beginners learn skiing on gentle bunny slopes with friendly**[ instructors]**</sub><br>**chess** 0.1201<br><sub>At big tournaments, chess players sit silently with a ticking clock beside**[ them]**</sub> |

</details>

<details><summary><b>.</b> <sub>token 135 · position 134 · id 13</sub></summary>

| Layer | raw | pc64 |
|---|---|---|
| L7 | **zebra** 0.4314<br><sub>All day long the zebra nibbles grass and keeps an eye out for danger**[.]**</sub><br>**tiger** 0.4259<br><sub>Unlike most cats, the tiger enjoys splashing and cooling off in water**[.]**</sub><br>**elephant** 0.4257<br><sub>Across Africa and Asia, the elephant makes its home in forests and grasslands**[.]**</sub> | **tiger** 0.1178<br><sub>Unlike most cats, the tiger enjoys splashing and cooling off in water**[.]**</sub><br>**yo-yo** 0.1140<br><sub>Dad dusts off his old yo-yo and shows everyone a trick from his childhood**[.]**</sub><br>**elephant** 0.1133<br><sub>People say an elephant never forgets, because it remembers friends for years**[.]**</sub> |
| L14 | **owl** 0.3217<br><sub>At night, the owl flies silently while hunting for mice in the fields**[.]**</sub><br>**sandcastle** 0.3212<br><sub>The rising tide slowly washes the sandcastle away at the end of the day**[.]**</sub><br>**owl** 0.3163<br><sub>An owl hoots softly from the treetops to call to its mate**[.]**</sub> | **elephant** 0.1185<br><sub>People say an elephant never forgets, because it remembers friends for years**[.]**</sub><br>**robot** 0.1173<br><sub>A playwright first used the word robot in a story about machine workers**[.]**</sub><br>**onion** 0.1017<br><sub>Garlic, chives, and the onion all belong to the same plant family**[.]**</sub> |
| L21 | **eagle** 0.4453<br><sub>Bird watchers use binoculars to follow an eagle circling over the valley**[.]**</sub><br>**tambourine** 0.4388<br><sub>Shaking the tambourine makes the little cymbals jingle all at once**[.]**</sub><br>**van** 0.4350<br><sub>Movers pack a big van with couches and boxes for a new home**[.]**</sub> | **van** 0.1562<br><sub>Movers pack a big van with couches and boxes for a new home**[.]**</sub><br>**seesaw** 0.1488<br><sub>Kids sing a rhyme as they bounce up and down on the seesaw together**[.]**</sub><br>**hippo** 0.1424<br><sub>Kids clap when the hippo yawns and shows its big teeth to the crowd**[.]**</sub> |
| L27 | **owl** 0.3744<br><sub>An owl hoots softly from the treetops to call to its mate**[.]**</sub><br>**monkey** 0.3718<br><sub>A howler monkey can be heard calling from miles away in the forest**[.]**</sub><br>**shelf** 0.3703<br><sub>Dad needed a ladder to reach the top shelf of the closet**[.]**</sub> | **hippo** 0.1187<br><sub>Kids clap when the hippo yawns and shows its big teeth to the crowd**[.]**</sub><br>**seesaw** 0.1112<br><sub>Kids sing a rhyme as they bounce up and down on the seesaw together**[.]**</sub><br>**robot** 0.1080<br><sub>Kids build a simple robot from a kit and program it to dance**[.]**</sub> |

</details>


Back to [`RECREATION.md`](RECREATION.md).
