# ROME na tři hodiny · návrh pro lektora

Použijte [tříhodinový notebook](long-notebook.ipynb).

Dokáže model přesunout Eiffelovu věž do Říma, odvodit novou zemi a přitom zachovat rok stavby? Na konci má každá dvojice ukázat jednu dvojici odpovědí před a po editaci a vysvětlit, co z ní lze vyvodit.

Předem si připravte běžící model a uložte ukázku odpovědí, graf trasování a výstup GRAM pro případ výpadku Colabu. Časy níže jsou rozpočet včetně diskuse, délka výpočtů závisí na GPU.

| Čas | Co dělat | Kdy jít dál |
| --- | --- | --- |
| 0–15 min | Spusťte obě buňky a přípravu modelu. Během načítání dvojice předpoví město, zemi a rok stavby po editaci. | Každá dvojice má tip. Kdo čeká na GPU, přidá se k sousedům. |
| 15–35 min | V záložce 1 ověřte původní odpověď, proveďte edit Paříž → Řím a porovnejte přímou otázku s parafrází. | Hlasujte, komu model odpověděl Řím na obě otázky. |
| 35–55 min | V záložce 2 porovnejte zemi a rok stavby s předpovědí. Zkontrolujte původní odpovědi. | Rozlište správný důsledek, vedlejší změnu a chybu přítomnou už před editací. Když se nic nerozbilo, ukažte úspěšnou kontrolu. |
| 55–75 min | V záložce 3 ponechte trasování na původních vahách. Začněte věží, pak přidejte Hamleta. Než se vykreslí druhá křivka, tipněte, zda bude mít vrchol ve stejné vrstvě. | Dvojice vysvětlí rozdíl mezi křivkou faktu a průměrem. Vrchol sám neurčuje vrstvu, kterou ROME změnilo. |
| 75–90 min | Přestávka a čas na obnovení přerušeného spojení. | Po návratu si ve dvojici vyměňte role. |
| 90–110 min | V záložce 4 zvolte Hamleta a rychlý režim. Ověřte fakt. Zkuste 5 a potom 15 iterací. Změňte pouze počet iterací. | Před dalším editem zapište odpovědi. Porovnejte parafrázi, kontrolu a čas v historii. Pokud nestíháte, rozdělte nastavení mezi dvojice. |
| 110–140 min | Dejte dvojicím 10 minut na návrh vlastního faktu a ověření původní odpovědi, 10 na edit a 10 na výměnu otázek. | Zkuste otázku od sousedů v prázdném chatu. Zaznamenejte, zda se změnila i nesouvisející odpověď. |
| 140–160 min | Bez resetu spusťte GRAM v záložce 5. Výpočet porovná původní a aktuální váhy. Během čekání ukažte, jak zápis ΔW jako vnějšího součinu dvou vektorů souvisí s jediným dominantním směrem. | Porovnejte skóre vrstvy 5 a spektrum změny. Vysvětlete, proč vysoké skóre samo nedokazuje, že model odpoví podle zadání. |
| 160–170 min | Tři dvojice mají po třech minutách na ukázku. | Vyberte různé případy, třeba úspěch, selhání parafráze a změnu kontroly. |
| 170–180 min | Rezerva a závěr. Vraťte se k úvodnímu hlasování. | Každý navrhne jednu další otázku, která by mohla změnit jeho závěr. |

## Jak držet tempo

- První edit ukažte na připraveném modelu, pokud účastníci v 15. minutě ještě stahují. Zdrojový kód otevírejte až po prvním výsledku.
- Před každým výpočtem dejte dvojicím minutu na předpověď. Jeden člověk ovládá rozhraní, druhý zapisuje. Během čekání si vymyslí otázku, která by jejich tip mohla vyvrátit.
- Rychlejší dvojice mohou porovnat stejnou otázku v prázdném chatu a po nápovědě. Oba chaty sdílejí historii. Pro nezávislou otázku vymažte konverzaci.
- Při skluzu vynechte druhý trasovaný fakt a použijte připravené grafy GRAM. Zachovejte čas na vlastní edit a společný rozbor.
- Před resetem si výsledky opište. Reset smaže historii, další edit začíná z původních vah a záložka 2 při spuštění nahradí vlastní edit scénářem s věží.

## Zápis pro dvojici

| Otázka | Co čekáme po editaci | Před | Po | Co z toho plyne |
| --- | --- | --- | --- | --- |
| Přímá otázka | | | | |
| Nová formulace | | | | |
| Odvozený důsledek | | | | |
| Nezávislá kontrola | | | | |
