# ROME workshop

- [Původní krátká verze](clean-notebook.ipynb) začíná trasováním. [Otevřít v Colabu](https://colab.research.google.com/github/Security-FIT/Latium/blob/workshop-version/workshop/clean-notebook.ipynb)
- [Tříhodinová verze](long-notebook.ipynb) začíná editací a obsahuje experimenty ve dvojicích. [Otevřít v Colabu](https://colab.research.google.com/github/Security-FIT/Latium/blob/workshop-version/workshop/long-notebook.ipynb)

1. Vyberte CUDA GPU runtime a spusťte obě kódové buňky shora dolů.
2. V první buňce ponechte předvyplněný `COVARIANCE_DRIVE_URL`, nebo vložte vlastní
   Google Drive odkaz na kovarianci. Pro soukromý soubor zapněte `AUTHENTICATE_DRIVE`.
3. Otevřete vypsaný odkaz `https://….gradio.live` a klikněte na **Připravit model**.
   Kovarianci můžete místo Drive odkazu nahrát jako `.pt` přímo v Gradio.
4. Projděte záložky v pořadí vybraného workshopu.

Both versions open in Czech. Select **English** at the top of Gradio to switch the interface.
Clear the checkbox to return to Czech. The switch leaves your prompts and chat history intact.

[Plán pro lektora na 180 minut a pracovní list](facilitator.md)

**Implementaci ani nastavení checkoutu není potřeba upravovat.** `LOCAL_LATIUM`
a `LATIUM_REF` ponechte na výchozích hodnotách; vlastní fakta zadáváte v Gradio.
Notebook importuje frontend i výpočty z větve `workshop-version`, nekopíruje jejich
implementaci. Výchozí `SEED = 42` lze změnit v první buňce.

Podrobnosti jsou v [návodu k workshopu](../src/workshop/README.md).
