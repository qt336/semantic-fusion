# Qwen3-8B 英文语义词组扩充

固定此前的 25 分类探针，在第 15 层的 b 位置读取注意力输出与正常 MLP 输出之和。遮挡范围为第 0–15 层，含两端。每个不同词组计一次。

| 词组范围 | 不同词组 | 不同目标词 | 未遮挡正确 | 遮挡后正确 |
|---|---:|---:|---:|---:|
| 原组 | 25 | 25 | 76.0% (19/25) | 100.0% (25/25) |
| 新增 | 182 | 24 | 87.9% (160/182) | 100.0% (182/182) |
| 合并 | 207 | 25 | 86.5% (179/207) | 100.0% (207/207) |

原有留出随机对照仍为 199/200。合并语义组按 25 个目标词等权计，未遮挡准确率为 86.7%。

新增候选在运行模型前人工选定，要求是 Princeton WordNet 3.1 收录的双词名词表达。使用原实验的完整无逗号模板实际验证 a、b、c 各占一个 token。新词对与原探针的训练、验证及其他测试词对均不重叠。目标词沿用原 25 类，分类器及标准化参数固定。遮挡全部前 16 层时，同一 b 的不同搭配不能提供独立的遮挡恢复证据。

[WordNet 3.1 词典数据](https://wordnetcode.princeton.edu/wn3.1.dict.tar.gz)

## 新增词组

| 第二个词 | 词组 |
|---|---|
| age | bronze age, drinking age, golden age, information age, iron age, mental age, middle age, old age, space age, voting age |
| aid | financial aid, foreign aid, hearing aid, mutual aid, teaching aid |
| card | bank card, baseball card, birthday card, boarding card, business card, calling card, cash card, charge card, debit card, donor card, face card, flash card, green card, greeting card, identity card, library card, membership card, playing card, punch card, ration card, report card, smart card, sympathy card, trading card, trump card, wild card |
| class | art class, economy class, first class, graduating class, master class, ruling class, second class, social class, upper class, working class |
| cream | coconut cream, cold cream, double cream, egg cream, face cream, hand cream, heavy cream, shaving cream, sour cream, whipped cream, whipping cream |
| dog | attack dog, bird dog, chili dog, guard dog, guide dog, hunting dog, police dog, sausage dog, sled dog, top dog, toy dog, working dog |
| drive | cattle drive, disk drive, line drive, sex drive, tape drive, test drive |
| end | bitter end, loose end, rear end, split end, tail end, tight end |
| engine | diesel engine, fire engine, heat engine, ion engine, jet engine, rocket engine, rotary engine, steam engine |
| estate | fourth estate, housing estate, landed estate, life estate, third estate |
| food | comfort food, convenience food, finger food, frozen food, health food, junk food, pet food, snack food, soul food |
| gas | coal gas, greenhouse gas, ideal gas, inert gas, laughing gas, mustard gas, nerve gas, noble gas, poison gas, sewer gas, tear gas |
| hockey | field hockey |
| hole | bullet hole, golf hole, ozone hole, rabbit hole, swimming hole, watering hole |
| market | bear market, black market, bull market, flea market, futures market, gray market, labor market, money market, spot market |
| minister | cabinet minister, finance minister, foreign minister |
| moon | blue moon, harvest moon, new moon |
| office | box office, home office, public office, ticket office |
| reaction | allergic reaction, chemical reaction, immune reaction, nuclear reaction |
| school | business school, charter school, dental school, driving school, elementary school, finishing school, grad school, graduate school, grammar school, law school, medical school, middle school, night school, nursery school, nursing school, prep school, primary school, public school, secondary school, summer school, trade school |
| sense | horse sense, moral sense, sixth sense, word sense |
| tape | adhesive tape, cassette tape, duct tape, magnetic tape, masking tape, ticker tape |
| tennis | lawn tennis |
| warming | greenhouse warming |
