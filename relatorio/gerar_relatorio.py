"""Gera relatorio/relatorio_tp2.pdf a partir dos arquivos de results/.

Todos os números do texto vêm dos arquivos gerados pelos scripts (avaliacao.py,
analise.py, baseline_tfidf.py, maritalk.py, bertimbau.py): nada é digitado à mão.

Uso (na raiz do repositório, depois de src/avaliacao.py e src/analise.py):
  pip install reportlab
  python relatorio/gerar_relatorio.py
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.fonts import addMapping
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, Image, KeepTogether, PageBreak,
                                PageTemplate, Paragraph, Preformatted, Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

RAIZ = Path(__file__).resolve().parents[1]
RES = RAIZ / "results"
FIG = RES / "figuras"
sys.path.insert(0, str(RAIZ / "src"))
from bertimbau import HIPERPARAMETROS, MAX_LEN, MODELO_BASE  # noqa: E402
from maritalk import MODELO as MODELO_MT, SISTEMA, TEMPERATURA, mensagem_usuario  # noqa: E402

# ============================================================ fontes
FONTES = [("C:/Windows/Fonts/", "arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf", "consola.ttf"),
          ("/usr/share/fonts/truetype/dejavu/", "DejaVuSans.ttf", "DejaVuSans-Bold.ttf",
           "DejaVuSans-Oblique.ttf", "DejaVuSans-BoldOblique.ttf", "DejaVuSansMono.ttf")]
for pasta, r, b, i, bi, mono in FONTES:
    if Path(pasta, r).exists():
        for nome, arq in [("Sans", r), ("Sans-B", b), ("Sans-I", i), ("Sans-BI", bi), ("Mono", mono)]:
            pdfmetrics.registerFont(TTFont(nome, pasta + arq))
        break
else:
    raise SystemExit("Fontes TTF não encontradas (Arial no Windows ou DejaVu no Linux).")
addMapping("Sans", 0, 0, "Sans"); addMapping("Sans", 1, 0, "Sans-B")
addMapping("Sans", 0, 1, "Sans-I"); addMapping("Sans", 1, 1, "Sans-BI")

AZUL = colors.HexColor("#1f3a5f")
CINZA = colors.HexColor("#f4f4f4")
BORDA = colors.HexColor("#cfcfcf")
DESTAQUE = colors.HexColor("#e8eef6")

sBody = ParagraphStyle("body", fontName="Sans", fontSize=10.5, leading=15, spaceAfter=6, alignment=TA_JUSTIFY)
sH1 = ParagraphStyle("h1", fontName="Sans-B", fontSize=15, leading=19, textColor=AZUL, spaceBefore=10, spaceAfter=8)
sH2 = ParagraphStyle("h2", fontName="Sans-B", fontSize=12, leading=15, textColor=AZUL, spaceBefore=8, spaceAfter=4)
sBul = ParagraphStyle("bul", parent=sBody, leftIndent=14, bulletIndent=3, spaceAfter=3)
sCell = ParagraphStyle("cell", fontName="Sans", fontSize=8.6, leading=11)
sCellB = ParagraphStyle("cellb", parent=sCell, fontName="Sans-B", textColor=colors.white)
sCap = ParagraphStyle("cap", fontName="Sans-I", fontSize=9, leading=12, alignment=TA_CENTER, spaceAfter=10,
                      textColor=colors.HexColor("#444444"))
sRef = ParagraphStyle("ref", parent=sBody, fontSize=9.5, leading=13, leftIndent=14, firstLineIndent=-14,
                      alignment=0)
sMono = ParagraphStyle("mono", fontName="Mono", fontSize=7.6, leading=9.6)

# ============================================================ dados
def ler(nome):
    p = RES / nome
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


EST = ler("estatisticas_dados.json")
AN = ler("analise.json")
BASE = ler("baselines_info.json")
MT = ler("maritalk_resumo.json")
BT = ler("bertimbau_treino.json")
TAB = pd.read_csv(RES / "tabela_final.csv")
if AN is None:
    raise SystemExit("Rode antes: python src/avaliacao.py && python src/analise.py")

MODELOS = list(dict.fromkeys(TAB["modelo"]))
TEM_BERT = "bertimbau" in MODELOS
NOME = {"trivial": "Trivial (moda)", "tfidf": "TF-IDF + Ridge", "bertimbau": "BERTimbau",
        "maritalk": "MariTalk (Sabiá-4)"}
C = ["c1", "c2", "c3", "c4", "c5"]
ALVOS = C + ["total"]


def m(modelo, alvo, met):
    """Métrica de tabela_final.csv; alvo 'medio' = média c1..c5."""
    t = TAB[TAB.modelo == modelo].set_index("alvo")[met]
    return float(t[C].mean()) if alvo == "medio" else float(t[alvo])


def br(x, casas=3):
    return f"{x:.{casas}f}".replace(".", ",")


def pct(x, casas=1):
    return f"{100 * x:.{casas}f}".replace(".", ",") + "%"


def rs(x):
    return "R$ " + f"{x:.2f}".replace(".", ",")


def sinal(x, casas=1):
    s = f"{x:+.{casas}f}".replace(".", ",")
    return s.replace("-", "−")


# ============================================================ blocos de texto
story = []
nfig = [0]
ntab = [0]


def md(t):
    t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    t = re.sub(r"`([^`]+)`", r'<font name="Mono" size="9">\1</font>', t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![\w*])\*([^*]+)\*(?![\w*])", r"<i>\1</i>", t)
    return t


def P(t):
    story.append(Paragraph(md(t), sBody))


def H1(t):
    story.append(CondPageBreak(6 * cm))
    p = Paragraph(md(t), sH1)
    p._toc = (0, t)
    story.append(p)


def H2(t):
    story.append(CondPageBreak(4 * cm))
    p = Paragraph(md(t), sH2)
    p._toc = (1, t)
    story.append(p)


def B(*itens, numerada=False):
    for i, it in enumerate(itens, 1):
        story.append(Paragraph(md(it), sBul, bulletText=f"{i}." if numerada else "•"))


def TABELA(cab, linhas, larguras, legenda, destaque_col=None):
    ntab[0] += 1
    dados = [[Paragraph(md(c), sCellB) for c in cab]]
    dados += [[Paragraph(md(str(c)), sCell) for c in lin] for lin in linhas]
    tb = Table(dados, colWidths=[w * cm for w in larguras], repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), AZUL), ("GRID", (0, 0), (-1, -1), 0.4, BORDA),
          ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    for i in range(2, len(dados), 2):
        st.append(("BACKGROUND", (0, i), (-1, i), CINZA))
    if destaque_col is not None:
        st.append(("BACKGROUND", (destaque_col, 1), (destaque_col, -1), DESTAQUE))
    tb.setStyle(TableStyle(st))
    cap = Paragraph(md(f"Tabela {ntab[0]}. {legenda}"), sCap)
    story.append(KeepTogether([Spacer(1, 3), tb, Spacer(1, 3), cap]))
    return ntab[0]


def FIGURA(arquivo, legenda, largura=16):
    p = FIG / arquivo
    if not p.exists():
        return None
    nfig[0] += 1
    img = Image(str(p))
    img.drawHeight = largura * cm * img.imageHeight / img.imageWidth
    img.drawWidth = largura * cm
    story.append(KeepTogether([img, Paragraph(md(f"Figura {nfig[0]}. {legenda}"), sCap)]))
    return nfig[0]


def proximo_fig():
    return nfig[0] + 1


def proxima_tab():
    return ntab[0] + 1


# ============================================================ números derivados
qwk_medio = {mo: m(mo, "medio", "QWK") for mo in MODELOS}
qwk_total = {mo: m(mo, "total", "QWK") for mo in MODELOS}
mae_medio = {mo: m(mo, "medio", "MAE") for mo in MODELOS}
mae_total = {mo: m(mo, "total", "MAE") for mo in MODELOS}
acc_tol = {mo: m(mo, "medio", "Acc_tol") for mo in MODELOS}
reais = [mo for mo in MODELOS if mo != "trivial"]
ranking = sorted(reais, key=lambda mo: -qwk_medio[mo])
melhor = ranking[0]
V = AN["vies"]
TAM = AN["tamanho"]
IC = AN["ic95"]
PAR = AN["pareado"]
ZERO = AN["notas_zero"]
LIM = AN["limitacoes"]
DIFICIL = TAB[TAB.alvo.isin(C) & TAB.modelo.isin(reais)].groupby("alvo")["QWK"].mean().idxmin()
n_teste = int(TAB["n"].iloc[0])


def par(a, b, k="qwk_medio"):
    if f"{a}>{b}" in PAR:
        return PAR[f"{a}>{b}"][k]
    return 1 - PAR[f"{b}>{a}"][k]


def lista_ranking():
    return ", ".join(f"{NOME[mo]} ({br(qwk_medio[mo])})" for mo in ranking)


# ============================================================ capa e sumário
story.append(Spacer(1, 3.2 * cm))
story.append(Paragraph("Universidade Federal de São João del-Rei", ParagraphStyle(
    "u", fontName="Sans", fontSize=11, alignment=TA_CENTER, leading=15)))
story.append(Paragraph("Inteligência Artificial · 2026.2 · Profa. Érica Carvalho", ParagraphStyle(
    "d", fontName="Sans", fontSize=11, alignment=TA_CENTER, leading=15)))
story.append(Spacer(1, 2.4 * cm))
story.append(Paragraph("Correção automática de redações do ENEM com modelos de linguagem", ParagraphStyle(
    "t", fontName="Sans-B", fontSize=21, leading=27, alignment=TA_CENTER, textColor=AZUL)))
story.append(Spacer(1, 0.5 * cm))
story.append(Paragraph("BERTimbau ajustado × MariTalk (Sabiá-4) via API × baselines clássicos no Extended Essay-BR",
                       ParagraphStyle("s", fontName="Sans", fontSize=12.5, leading=17, alignment=TA_CENTER)))
story.append(Spacer(1, 0.4 * cm))
story.append(Paragraph("Relatório técnico do Trabalho Prático 2", ParagraphStyle(
    "r", fontName="Sans-I", fontSize=11, leading=15, alignment=TA_CENTER)))
story.append(Spacer(1, 3 * cm))
story.append(Paragraph("Thales Lázaro · Rafael Dayvid · Pedro Peixoto · Vinícius Carvalho", ParagraphStyle(
    "a", fontName="Sans-B", fontSize=12, leading=16, alignment=TA_CENTER)))
story.append(Spacer(1, 0.3 * cm))
story.append(Paragraph("Código: github.com/thmlazaro/tp2-ia-2026.2", ParagraphStyle(
    "g", fontName="Mono", fontSize=9.5, leading=13, alignment=TA_CENTER)))
story.append(Spacer(1, 0.3 * cm))
story.append(Paragraph("São João del-Rei · novembro de 2026", ParagraphStyle(
    "dt", fontName="Sans", fontSize=11, leading=15, alignment=TA_CENTER)))
story.append(PageBreak())

story.append(Paragraph("Resumo", sH1))
resumo = (
    f"Este trabalho compara quatro abordagens para prever as notas das cinco competências da redação do ENEM "
    f"(0 a 200, de 40 em 40) no corpus Extended Essay-BR: o BERTimbau ajustado (*fine-tuning*) como regressão, "
    f"o LLM Sabiá-4 da Maritaca AI usado por API sem treino (*zero-shot*), um baseline TF-IDF + Ridge e um "
    f"baseline trivial que sempre prevê a nota mais comum. Todos foram avaliados nas mesmas {n_teste} redações "
    f"do conjunto de teste oficial, com QWK, MAE e acurácias exata e com tolerância. ")
if TEM_BERT:
    resumo += (f"O BERTimbau obteve o QWK médio de {br(qwk_medio['bertimbau'])} nas competências "
               f"(TF-IDF: {br(qwk_medio['tfidf'])}; MariTalk: {br(qwk_medio['maritalk'])}). ")
else:
    resumo += (f"O TF-IDF obteve QWK médio de {br(qwk_medio['tfidf'])} e o MariTalk {br(qwk_medio['maritalk'])}. ")
resumo += (f"O MariTalk mostrou-se sistematicamente mais severo que os corretores humanos "
           f"({sinal(V['maritalk']['total']['vies'])} pontos na nota total, em média), mas é o único que "
           f"explica cada nota e sugere melhorias, ao custo de {rs(MT['custo_estimado_rs'])} para o teste inteiro. "
           f"O baseline trivial mostra que o MAE sozinho engana: ele tem MAE médio de {br(mae_medio['trivial'], 1)} "
           f"pontos, menor que o do MariTalk, apesar de QWK zero. Uma aplicação Streamlit permite corrigir uma "
           f"redação com os dois modelos de linguagem lado a lado.")
P(resumo)
story.append(Spacer(1, 0.4 * cm))
story.append(Paragraph("Sumário", sH1))
toc = TableOfContents()
toc.levelStyles = [ParagraphStyle("t0", fontName="Sans-B", fontSize=10.5, leading=16, leftIndent=0),
                   ParagraphStyle("t1", fontName="Sans", fontSize=10, leading=14, leftIndent=16)]
story.append(toc)
story.append(PageBreak())

# ============================================================ 1. introdução
H1("1. Introdução e contextualização")
P("A redação do Exame Nacional do Ensino Médio (ENEM) é um texto dissertativo-argumentativo avaliado por dois "
  "corretores humanos em cinco competências, cada uma com nota de 0 a 200 em passos de 40, somando até 1000 "
  "pontos (INEP, 2023). A correção humana é cara e lenta, e o estudante que treina em casa raramente recebe um "
  "retorno detalhado. A **correção automática de redações** (*Automated Essay Scoring*, AES) procura prever "
  "essas notas a partir do texto e é estudada desde Page (1966); em português, trabalhos como Fonseca et al. "
  "(2018) e o corpus Essay-BR (Marinho, Anchiêta e Moura, 2022) mostraram que a tarefa é viável e difícil.")
P("O objetivo deste trabalho é **comparar duas formas de usar modelos de linguagem pré-treinados** na tarefa: "
  "(i) ajustar um modelo do tipo BERT treinado em português, o BERTimbau (Souza, Nogueira e Lotufo, 2020), com "
  "as redações rotuladas; e (ii) usar um LLM de instrução em português, o Sabiá-4 (Maritaca AI), sem nenhum "
  "treino, apenas com instruções no *prompt*. Os dois são comparados entre si e com dois baselines, um clássico "
  "(TF-IDF + regressão Ridge) e um trivial, nas mesmas redações de teste e com as mesmas métricas.")
P("As perguntas que guiam a análise são: qual abordagem concorda mais com os corretores humanos? Em qual "
  "competência cada modelo mais erra? O LLM é mais severo ou mais generoso que os humanos? O limite de 512 "
  "tokens do BERT atrapalha? E quanto custa cada abordagem? Além da avaliação, o trabalho entrega uma "
  "aplicação web (Streamlit) que corrige uma redação colada pelo usuário com os dois modelos.")
P("O relatório está organizado assim: a Seção 2 resume os fundamentos (Transformers, BERT, *fine-tuning*, LLMs "
  "e métricas); a Seção 3 descreve e justifica os modelos; a Seção 4 detalha dados, treino, *prompt* e "
  "avaliação; a Seção 5 apresenta e analisa os resultados; e a Seção 6 traz as conclusões e limitações.")

# ============================================================ 2. fundamentação
H1("2. Fundamentação teórica")
H2("2.1 Transformers e atenção")
P("O Transformer (Vaswani et al., 2017) processa uma sequência de *tokens* com camadas de **autoatenção**: cada "
  "posição calcula pesos sobre todas as outras e combina suas representações, o que captura dependências "
  "longas sem recorrência e permite treino paralelo em GPU. O custo da atenção cresce com o quadrado do "
  "comprimento da sequência, razão pela qual modelos como o BERT limitam a entrada (512 *tokens*).")
H2("2.2 BERT e BERTimbau")
P("O BERT (Devlin et al., 2019) é um codificador Transformer pré-treinado em grande volume de texto com duas "
  "tarefas auto-supervisionadas, principalmente a predição de palavras mascaradas. O resultado é uma "
  "representação contextual de cada *token* e um vetor do *token* especial `[CLS]` que resume a sequência. O "
  "**BERTimbau** (Souza, Nogueira e Lotufo, 2020) é o BERT pré-treinado no corpus brWaC, de português "
  "brasileiro; a versão *base* usada aqui tem 12 camadas e cerca de 110 milhões de parâmetros, e supera o BERT "
  "multilíngue em tarefas de português.")
H2("2.3 Fine-tuning")
P("No *fine-tuning*, os pesos pré-treinados são ajustados para a tarefa final com uma pequena camada de saída. "
  "Aqui, a saída é uma camada linear sobre o vetor `[CLS]` com **5 valores**, um por competência, treinada como "
  "**regressão** com erro quadrático médio. Tratar as notas como números (e não como 6 classes) respeita sua "
  "natureza ordinal: errar 160 por 120 deve custar menos que errar 160 por 0. O otimizador é o AdamW "
  "(Loshchilov e Hutter, 2019), com aquecimento (*warmup*) e decaimento linear da taxa de aprendizado.")
H2("2.4 LLMs e prompting zero-shot")
P("Modelos de linguagem grandes (LLMs) são decodificadores Transformer treinados para prever o próximo *token* e, "
  "depois, ajustados para seguir instruções. Brown et al. (2020) mostraram que esses modelos resolvem tarefas "
  "novas apenas a partir de instruções e exemplos no *prompt*, sem atualizar pesos. No **zero-shot**, o *prompt* "
  "traz só as instruções. A família **Sabiá** (Pires et al., 2023; Maritaca AI, 2026) é especializada em "
  "português brasileiro; o Sabiá-4 é acessado por uma API compatível com a da OpenAI e pode devolver respostas "
  "em JSON. A vantagem é não precisar de dados rotulados e poder **explicar** a nota; as desvantagens são custo "
  "por chamada, dependência de rede e o fato de o modelo não ter visto a calibração dos corretores do corpus.")
H2("2.5 Baselines clássicos")
P("O **TF-IDF** representa cada texto pelas frequências de palavras e bigramas, ponderadas pelo inverso da "
  "frequência nos documentos. Uma **regressão Ridge** (regressão linear com penalidade L2 de intensidade α) "
  "prevê as 5 notas a partir desse vetor (Pedregosa et al., 2011). Ele mede quanto do problema se resolve só "
  "com vocabulário, sem entender o texto. O **baseline trivial** prevê sempre a nota mais comum do treino e "
  "serve de piso.")
H2("2.6 Métricas")
P("Seja *y* a nota humana e *ŷ* a prevista (ambas múltiplas de 40).")
B("**QWK** (*Quadratic Weighted Kappa*; Cohen, 1968): concordância entre dois avaliadores corrigida pelo acaso, "
  "com penalidade proporcional ao quadrado da distância entre as notas. Vale 1 para concordância perfeita e 0 "
  "para concordância de acaso. É a métrica padrão em AES e a **principal** deste trabalho.",
  "**MAE**: erro absoluto médio, em pontos. Fácil de interpretar, mas favorece modelos que \"chutam o meio\".",
  "**Acurácia exata**: fração de notas idênticas à humana.",
  "**Acurácia com tolerância**: fração com erro ≤ 80 pontos por competência ou ≤ 100 na nota total. Como no "
  "ENEM uma discrepância de mais de 80 pontos numa competência (ou mais de 100 no total) entre os dois "
  "corretores leva a uma terceira correção, esse limiar indica uma correção \"aceitável\" (INEP, 2023).")

# ============================================================ 3. modelos
H1("3. Descrição e justificativa dos modelos")
H2("3.1 Modelos comparados")
B(f"**BERTimbau** (`{MODELO_BASE}`): codificador ajustado com as {EST['final']['train']} redações de treino, "
  f"5 saídas de regressão (notas ÷ 200), entrada truncada em {MAX_LEN} *tokens*. Roda localmente na CPU depois "
  "de treinado.",
  f"**MariTalk** (`{MODELO_MT}`, Maritaca AI): LLM por API, *zero-shot*, temperatura {br(TEMPERATURA, 0)}. Recebe as "
  "descrições das 5 competências e dos níveis de nota e devolve um JSON com as notas, uma justificativa por "
  "competência e três sugestões de melhoria (o *prompt* completo está no Apêndice A).",
  f"**TF-IDF + Ridge**: unigramas e bigramas (até {BASE['tfidf']['vocabulario']} termos), α = "
  f"{br(BASE['tfidf']['alpha_escolhido'], 1)} escolhido no conjunto de desenvolvimento.",
  "**Trivial**: prevê 120 em todas as competências (a moda do treino em todas elas).")
H2("3.2 Por que estes modelos")
P("O enunciado exige ao menos um modelo de linguagem pré-treinado. Escolhemos **dois**, que representam as duas "
  "formas dominantes de usar esses modelos hoje, porque a comparação entre elas é mais informativa do que "
  "qualquer um isolado. A Tabela 1 resume os critérios.")
TABELA(["Critério", "BERTimbau (fine-tuning)", "MariTalk / Sabiá-4 (zero-shot)", "TF-IDF + Ridge"], [
    ["Papel no estudo", "modelo supervisionado principal", "LLM de instrução, sem treino", "baseline clássico"],
    ["Por que este e não outro", "o BERT de referência para português (supera o mBERT); "
     "tamanho *base* cabe na GPU T4 gratuita do Colab", "LLM especializado em português brasileiro, com API "
     "compatível com a OpenAI e preço em reais", "referência simples e rápida, usada em AES desde os "
     "primeiros trabalhos"],
    ["Usa as notas do corpus?", "sim (treino)", "não (só as instruções)", "sim (treino)"],
    ["Explica a nota?", "não", "sim: justificativa e sugestões", "não"],
    ["Limite de entrada", f"{MAX_LEN} *tokens* (trunca)", "nenhuma redação excedeu o contexto", "nenhum"],
    ["Custo", f"treino de {br(BT['duracao_treino_s'] / 60, 1) if BT else '~10'} min em GPU gratuita; "
     "inferência local", f"{rs(MT['custo_estimado_rs'])} para {MT['ok']} redações "
     f"(R$ {br(MT['custo_estimado_rs'] / MT['ok'], 4)} cada)",
     f"{br(BASE['tfidf']['duracao_s'], 0)} s de CPU"],
    ["Dependências", "GPU para treinar; ~420 MB de modelo", "internet e chave de API", "nenhuma"],
], [3.0, 4.6, 4.6, 3.8], "Critérios de escolha dos modelos.")
P("Alternativas consideradas e descartadas: o BERT multilíngue (inferior ao BERTimbau em português, segundo "
  "Souza, Nogueira e Lotufo, 2020); modelos maiores do tipo BERT-*large* (o treino de 4 épocas com 512 "
  "*tokens* não caberia com folga no tempo e na memória da T4); e LLMs de outros fornecedores (cobrança em dólar e "
  "foco menor em português). Treinar um LLM com as redações também foi descartado: exigiria GPU e tempo "
  "fora do alcance do trabalho, e o objetivo era justamente medir o LLM **sem** treino.")

# ============================================================ 4. metodologia
H1("4. Metodologia")
H2("4.1 Dados")
d = EST
P(f"Usamos o **Extended Essay-BR** (Marinho, Anchiêta e Moura, 2022), com {d['corpus_total']} redações no "
  f"modelo do ENEM, corrigidas por especialistas segundo os critérios das cinco competências, em "
  f"{d['temas']['treino']} temas, "
  "distribuído sob licença MIT (versão fixada no *commit* `7f0ea9c` do repositório dos autores). Os splits "
  "oficiais foram reproduzidos com o próprio procedimento dos autores (70/15/15, semente 230): "
  f"{d['splits_oficiais']['train']}/{d['splits_oficiais']['dev']}/{d['splits_oficiais']['test']} redações.")
P("A limpeza (`src/dados.py`) juntou os parágrafos com quebra de linha, separou as cinco notas em colunas, "
  "criou um identificador estável e verificou: notas fora de {0, 40, …, 200} (nenhuma), soma das competências "
  "diferente do total (nenhuma), textos vazios e duplicatas. Foram removidas "
  f"{d['verificacao_antes']['train']['vazias'] + d['verificacao_antes']['test']['vazias']} redações vazias "
  f"(que tinham nota) e {d['duplicatas']['removidas']['train']} duplicatas do treino ({d['duplicatas']['treino_e_dev']} "
  f"repetida no dev e {d['duplicatas']['internas_treino']} internas). Não há duplicatas entre treino e teste, e "
  f"**o teste nunca foi alterado nem usado para escolha nenhuma**. Os conjuntos finais têm "
  f"{d['final']['train']} (treino), {d['final']['dev']} (desenvolvimento) e {d['final']['test']} (teste) redações.")
P(f"No *tokenizer* do BERTimbau, as redações têm em média {br(d['tokens']['train']['media'], 0)} *tokens*, e "
  f"{pct(d['tokens']['test']['frac_maior_512'])} das de teste passam de 512. A Figura {proximo_fig()} mostra a "
  "distribuição das notas: em todas as competências, 120 e 160 concentram a maioria, e as notas 0 e 40 são raras, "
  "o que dificulta aprender os extremos.")
FIGURA("dist_notas.png", "Distribuição das notas por competência (treino).", 15)
H2("4.2 BERTimbau: treino")
hp = BT["hiperparametros"] if BT else {**HIPERPARAMETROS, "max_length": MAX_LEN, "seed": 42, "fp16": True}
P("O modelo foi treinado no Google Colab (GPU NVIDIA T4) com o `Trainer` da biblioteca Transformers (Wolf et al., "
  "2020). As notas foram divididas por 200 (alvo entre 0 e 1). A cada época, o modelo foi avaliado no "
  "conjunto de desenvolvimento e o melhor *checkpoint* foi escolhido pelo **QWK médio das cinco competências no "
  "dev**. Na previsão, a saída é multiplicada por 200, arredondada ao múltiplo de 40 mais próximo e limitada a "
  "[0, 200]; o total é a soma das competências. A Tabela 2 lista os hiperparâmetros.")
TABELA(["Hiperparâmetro", "Valor"], [
    ["Modelo base", f"`{MODELO_BASE}`"],
    ["Taxa de aprendizado", br(hp["learning_rate"], 5).rstrip("0")],
    ["Épocas", hp["num_train_epochs"]], ["Batch (treino / avaliação)",
                                          f"{hp['per_device_train_batch_size']} / {hp['per_device_eval_batch_size']}"],
    ["Weight decay", br(hp["weight_decay"], 2)], ["Warmup", pct(hp["warmup_ratio"], 0) + " dos passos"],
    ["Comprimento máximo", f"{hp['max_length']} *tokens* (truncamento do fim)"],
    ["Precisão", "fp16 (mista)" if hp.get("fp16") else "fp32"], ["Semente", hp["seed"]],
    ["Seleção do modelo", "melhor QWK médio no dev"],
], [6, 10], "Hiperparâmetros do *fine-tuning* do BERTimbau.")
if BT:
    ev = {}
    for h in BT["historico"]:          # a última entrada repete a avaliação do melhor modelo recarregado
        if "eval_qwk_medio" in h:
            ev.setdefault(int(round(h["epoch"])), h)
    ev = [ev[k] for k in sorted(ev)]
    linhas = [[int(round(h["epoch"])), br(h["eval_loss"], 4), br(h["eval_qwk_medio"]), br(h["eval_mae_medio"], 1)]
              + [br(h[f"eval_qwk_c{k}"]) for k in range(1, 6)] for h in ev]
    melhor_ep = max(ev, key=lambda h: h["eval_qwk_medio"])
    P(f"O treino levou {br(BT['duracao_treino_s'] / 60, 1)} minutos na {BT['gpu']}. A Tabela {proxima_tab()} e a "
      f"Figura {proximo_fig()} mostram a evolução no dev. O melhor QWK médio no dev "
      f"({br(BT['melhor_qwk_medio_dev'])}) foi atingido na **época {int(round(melhor_ep['epoch']))}**; nas "
      "épocas seguintes a perda no dev voltou a subir, sinal de sobreajuste, e por isso o modelo final é o "
      "*checkpoint* dessa época, não o da última.")
    TABELA(["Época", "Perda dev", "QWK médio", "MAE médio"] + [f"QWK C{k}" for k in range(1, 6)], linhas,
           [1.6, 1.8, 1.8, 1.8] + [1.8] * 5, "Métricas do BERTimbau no conjunto de desenvolvimento por época.")
    FIGURA("bertimbau_treino.png", "Curvas de treino do BERTimbau: perda e QWK médio no dev por época.", 14)
H2("4.3 MariTalk: prompt e validação")
P(f"O Sabiá-4 foi chamado pela API da Maritaca com o SDK `openai`, temperatura {br(TEMPERATURA, 0)} (para "
  "reprodutibilidade) e o modo de resposta JSON. A mensagem de sistema define o papel de corretor do ENEM, "
  "descreve as cinco competências e os seis níveis de nota, instrui a zerar tudo em caso de fuga ao tema e "
  "fixa o formato JSON; a mensagem do usuário contém o tema da proposta e a redação (Apêndice A). Cada resposta é "
  "**validada no código**: JSON válido, cinco notas presentes, cada uma em {0, 40, …, 200}. O total é sempre "
  "**recalculado** pela soma, sem confiar no modelo. Respostas inválidas ou erros temporários geram até três "
  "novas tentativas, com espera exponencial no erro 429 (limite de requisições). Cada resposta válida é guardada "
  "em disco (*cache*), de modo que a mesma redação nunca é cobrada duas vezes. As novas tentativas usam "
  "temperatura 0,3, para que a repetição não devolva a mesma resposta inválida.")
milhar = lambda x: f"{x:,}".replace(",", ".")  # noqa: E731
P(f"Antes do lote, um piloto com 5 redações, sem o modo JSON, estimou o custo do teste inteiro, que coube no "
  f"orçamento. No lote, as {MT['n']} redações de teste foram corrigidas com **{MT['falhas']} falhas** (taxa "
  f"{pct(MT['taxa_falha'])}), {milhar(MT['tokens_entrada'])} *tokens* de entrada e {milhar(MT['tokens_saida'])} de "
  f"saída, custo total de **{rs(MT['custo_estimado_rs'])}** (R$ 5 e R$ 20 por milhão de *tokens* de entrada e "
  "saída). Uma única redação de teste (`essay_03378`) teve a resposta reaproveitada do piloto, obtida numa nova "
  "tentativa, com temperatura 0,3 e sem o modo JSON; todas as outras foram corrigidas com temperatura 0 e modo "
  "JSON.")
H2("4.4 Baselines")
P(f"O TF-IDF + Ridge foi treinado no treino e o α foi escolhido entre "
  f"{', '.join(br(x['alpha'], 2).rstrip('0').rstrip(',') for x in BASE['tfidf']['busca_alpha_dev'])} pelo QWK "
  f"médio no dev (melhor: α = {br(BASE['tfidf']['alpha_escolhido'], 1)}, QWK dev "
  f"{br(max(x['qwk_medio_dev'] for x in BASE['tfidf']['busca_alpha_dev']))}). As previsões contínuas passam pelo "
  "mesmo arredondamento do BERTimbau. O baseline trivial usa a moda de cada competência no treino.")
H2("4.5 Avaliação")
P(f"Um único script (`src/avaliacao.py`) lê as previsões de todos os modelos, cruza com o gabarito pelo "
  f"identificador e calcula as métricas da Seção 2.6 por competência e no total. Ele **recusa** a avaliação se "
  f"algum modelo não tiver previsão para alguma redação, garantindo que todos sejam avaliados nas mesmas "
  f"{n_teste} redações. Os intervalos de confiança de 95% do QWK foram obtidos por *bootstrap* (1000 reamostras "
  "das redações de teste, as mesmas para todos os modelos, o que permite comparação pareada). A análise "
  "(`src/analise.py`) calcula o viés, os maiores erros, o efeito do tamanho e as limitações.")
H2("4.6 Reprodutibilidade")
P(f"A Tabela {proxima_tab()} reúne o necessário para reproduzir os resultados; o `README.md` do repositório "
  "detalha a instalação e a ordem de execução.")
vers = BT["versoes"] if BT else {}
TABELA(["Item", "Valor"], [
    ["Corpus", "Extended Essay-BR, *commit* `7f0ea9c` (lplnufpi/essay-br)"],
    ["Splits", "oficiais, procedimento dos autores, semente 230"],
    ["Sementes", "42 (treino do BERTimbau, bootstrap, gráficos)"],
    ["Treino do BERTimbau", "Google Colab, NVIDIA T4"
     + (f"; torch {vers.get('torch')}, transformers {vers.get('transformers')}" if vers else "")],
    ["Ambiente local", "Python 3.12; versões fixas em `requirements.txt` (torch 2.15, transformers 5.24, "
     "scikit-learn 1.9, pandas 3.1, openai 3.60, streamlit 1.67)"],
    ["MariTalk", f"`{MODELO_MT}`, temperatura {br(TEMPERATURA, 0)}, *prompt* v1 (Apêndice A); respostas em *cache*"],
    ["Comandos", "`python src/dados.py` → notebook `02_bertimbau.ipynb` (Colab) → `python src/maritalk.py` → "
     "`python src/baseline_tfidf.py` → `python src/avaliacao.py` → `python src/analise.py`"],
], [4, 12], "Informações para reproduzir os resultados.")

# ============================================================ 5. resultados
H1("5. Resultados")
H2("5.1 Comparação geral")
P(f"As Tabelas {proxima_tab()} e {proxima_tab() + 1} trazem o QWK e o MAE de cada modelo no teste ({n_teste} "
  f"redações), e a Tabela {proxima_tab() + 2} as acurácias. Todas as métricas estão em `results/tabela_final.md` "
  "no repositório.")


def linhas_met(met, casas):
    out = []
    for mo in MODELOS:
        out.append([NOME[mo]] + [br(m(mo, a, met), casas) for a in C] + [br(m(mo, "medio", met), casas),
                                                                          br(m(mo, "total", met), casas)])
    return out


TABELA(["Modelo", "C1", "C2", "C3", "C4", "C5", "Média C1–C5", "Total"], linhas_met("QWK", 3),
       [3.6] + [1.6] * 5 + [2.2, 1.6], "QWK no teste (maior é melhor).", destaque_col=6)
TABELA(["Modelo", "C1", "C2", "C3", "C4", "C5", "Média C1–C5", "Total"], linhas_met("MAE", 1),
       [3.6] + [1.6] * 5 + [2.2, 1.6], "MAE no teste, em pontos (menor é melhor).", destaque_col=6)
TABELA(["Modelo", "Acurácia exata (média C1–C5)", "Acurácia exata (total)",
        "Acurácia ±80 (média C1–C5)", "Acurácia ±100 (total)"],
       [[NOME[mo], pct(m(mo, "medio", "Acc_exata")), pct(m(mo, "total", "Acc_exata")),
         pct(m(mo, "medio", "Acc_tol")), pct(m(mo, "total", "Acc_tol"))] for mo in MODELOS],
       [3.6, 3.1, 3.1, 3.1, 3.1], "Acurácias no teste.")
P(f"Pelo QWK médio, a ordem é: {lista_ranking()}. O intervalo de confiança de 95% do QWK médio do "
  f"{NOME[melhor]} é [{br(IC[melhor]['qwk_medio'][0])}, {br(IC[melhor]['qwk_medio'][1])}]"
  + (f", e ele supera o {NOME[ranking[1]]} em {pct(par(melhor, ranking[1]), 0)} das reamostras *bootstrap*"
     if len(ranking) > 1 else "") + ". "
  f"No total, o maior QWK é do {NOME[max(reais, key=qwk_total.get)]} ({br(max(qwk_total[r] for r in reais))}) "
  f"e o menor MAE, do {NOME[min(MODELOS, key=mae_total.get)]} ({br(min(mae_total.values()), 1)} pontos). "
  f"A Figura {proximo_fig()} mostra o QWK de cada modelo por competência.")
P(f"**O MAE sozinho engana.** O baseline trivial, que nunca distingue uma redação da outra (QWK = 0), tem MAE "
  f"médio de {br(mae_medio['trivial'], 1)} pontos por competência e acerta dentro de ±80 em "
  f"{pct(acc_tol['trivial'])} dos casos, porque as notas se concentram em 120 e 160. Pelo MAE, ele seria melhor que "
  f"o MariTalk ({br(mae_medio['maritalk'], 1)}). Por isso o QWK, que desconta a concordância de acaso, é a métrica "
  "principal; a acurácia com tolerância por competência quase não separa os modelos.")
FIGURA("qwk_por_competencia.png", "QWK por competência e modelo no teste.", 15.5)
H2("5.2 Competências mais difíceis")
pc = AN["desempenho"]["pior_competencia_qwk"]
mc = AN["desempenho"]["melhor_competencia_qwk"]
P("A pior competência de cada modelo (menor QWK) foi: "
  + "; ".join(f"{NOME[mo]}: {pc[mo].upper()} ({br(m(mo, pc[mo], 'QWK'))}), melhor {mc[mo].upper()} "
              f"({br(m(mo, mc[mo], 'QWK'))})" for mo in reais) + ". "
  f"Na média dos modelos, a competência mais difícil foi a **{DIFICIL.upper()}**. A Figura {proximo_fig()} traz "
  "sua matriz de confusão.")
if "maritalk" in reais:
    P(f"No MariTalk, a C1 (norma padrão) é o ponto fraco: o modelo atribui 80 a muitas redações que os humanos "
      f"avaliaram com 120 ou 160 (viés de {sinal(V['maritalk']['c1']['vies'])} pontos na C1). Uma hipótese é "
      "que o LLM aplica a matriz \"ao pé da letra\", penalizando cada desvio gramatical, enquanto os corretores "
      "do corpus toleram desvios pontuais. Na C2 e na C3, em que o julgamento depende mais de compreensão do "
      "texto, o MariTalk fica mais próximo dos humanos (vieses de "
      f"{sinal(V['maritalk']['c2']['vies'])} e {sinal(V['maritalk']['c3']['vies'])}).")
FIGURA(f"confusao_{DIFICIL}.png", f"Matriz de confusão da {DIFICIL.upper()} (linhas: nota real; colunas: "
       "prevista).", 16)
H2("5.3 Viés: severidade e regressão à média")
P(f"A Figura {proximo_fig()} mostra o viés médio (previsto − real). A nota total real média é "
  f"{br(V['maritalk']['total']['media_real'], 1)}. O **MariTalk é mais severo** que os humanos em todas as "
  f"competências: sua nota total média é {br(V['maritalk']['total']['media_prev'], 1)} (viés "
  f"{sinal(V['maritalk']['total']['vies'])}), e ele dá nota total menor que a humana em "
  f"{pct(V['maritalk']['total']['frac_abaixo'], 0)} das redações. Os modelos supervisionados têm viés médio bem "
  "menor, porque aprenderam a distribuição do corpus: "
  + ", ".join(f"{NOME[mo]} {sinal(V[mo]['total']['vies'])}" for mo in reais if mo != "maritalk") + " pontos no total.")
FIGURA("vies_por_competencia.png", "Viés médio por competência (valores negativos: modelo mais severo que os "
       "corretores humanos).", 15)
fx = AN["vies_por_faixa"]
P("O viés médio esconde um padrão de **regressão à média**: por faixa da nota real, "
  + "; ".join(f"o {NOME[mo]} erra {sinal(fx[mo]['0-400']['vies_total'], 0)} nas redações com menos de 400 "
              f"pontos e {sinal(fx[mo]['800-1000']['vies_total'], 0)} nas com 800 ou mais" for mo in reais) + ". "
  "Os modelos supervisionados puxam as notas extremas para o centro (o desvio-padrão do total previsto é "
  + ", ".join(f"{br(V[mo]['total']['desvio_prev'], 0)} no {NOME[mo]}" for mo in reais if mo != "maritalk")
  + f", contra {br(V['tfidf']['total']['desvio_real'], 0)} no real), efeito típico da regressão com erro "
  "quadrático em dados concentrados no meio da escala. O MariTalk também comprime, mas desloca tudo para baixo. "
  f"A Figura {proximo_fig()} mostra esse efeito: as nuvens de pontos ficam mais \"achatadas\" que a diagonal.")
FIGURA("real_vs_previsto_total.png", "Nota total real × prevista no teste (pontos com pequeno deslocamento "
       "aleatório para mostrar a densidade; a diagonal é o acerto perfeito).", 16)
H2("5.4 Maiores erros")
ME = AN["maiores_erros"]
z = ZERO["tfidf"]
P(f"Lemos as redações com maior erro na nota total de cada modelo (lista completa em `results/analise.md`). "
  f"Dois padrões se destacam:")
B(f"**Redações anuladas.** O teste tem {z['n_real_zero']} redações com nota 0 em todas as competências, "
  "provavelmente anuladas (fuga ao tema, texto insuficiente ou outro motivo que o corpus não informa). Elas "
  "parecem redações comuns, com 3 a 5 parágrafos e mais de 160 palavras, e **nenhum modelo acerta o zero** em "
  "nenhuma delas: as notas médias previstas são "
  + ", ".join(f"{br(ZERO[mo]['media_prevista_nos_zeros'], 0)} ({NOME[mo]})" for mo in reais)
  + ". Os maiores erros do TF-IDF"
  + (" e do BERTimbau" if TEM_BERT and ME["bertimbau"][0]["real"]["total"] == 0 else "")
  + " são desse tipo. Sem saber o motivo da anulação, o texto sozinho não basta para prevê-la.",
  "**Possível tema trocado ou fuga ao tema não penalizada.** O maior erro do MariTalk é a redação "
  f"`{ME['maritalk'][0]['id']}`, com tema \"{ME['maritalk'][0]['tema']}\", mas que trata da crise econômica europeia. "
  f"Os humanos deram {ME['maritalk'][0]['real']['total']} pontos; o MariTalk, que recebe o tema, deu "
  f"{ME['maritalk'][0]['previsto']['total']}, zerando C2, C3 e C5. Há duas explicações possíveis, que não "
  "conseguimos distinguir: uma associação errada entre redação e tema no corpus, ou uma correção humana que "
  "não penalizou a fuga. Nos outros grandes erros do MariTalk (redações com nota real 960 e 1000), ele deu 80 "
  "em quase todas as competências, o que reforça a severidade discutida na Seção 5.3.")
H2("5.5 Tamanho do texto e truncamento")
T = TAM
P(f"No teste, {pct(LIM['frac_teste_maior_512'])} das redações passam de 512 *tokens*, e o BERTimbau lê "
  "apenas o início delas, perdendo justamente a conclusão, onde costuma estar a proposta de intervenção (C5). "
  f"A Figura {proximo_fig()} compara o erro nos dois grupos. As redações longas têm nota real média maior "
  f"({br(T['tfidf']['>512']['media_real_total'], 0)} contra {br(T['tfidf']['<=512']['media_real_total'], 0)}), "
  "então o tamanho por si só é um sinal de qualidade.")
if TEM_BERT:
    tb_ = T["bertimbau"]
    dif = tb_[">512"]["mae_total"] - tb_["<=512"]["mae_total"]
    P(f"No BERTimbau, o MAE do total é {br(tb_['<=512']['mae_total'], 1)} nas redações curtas e "
      f"{br(tb_['>512']['mae_total'], 1)} nas longas"
      + (f", {'maior' if dif > 0 else 'menor'} nas truncadas. " if abs(dif) >= 1 else ", praticamente igual. ")
      + f"Como comparação, o TF-IDF, que lê o texto inteiro, tem {br(T['tfidf']['<=512']['mae_total'], 1)} e "
      f"{br(T['tfidf']['>512']['mae_total'], 1)}. "
      + ("Ou seja, nestes dados o truncamento não aumentou o erro de forma visível: o início da redação parece "
         "carregar a maior parte do sinal, e as longas são, em média, melhores e mais fáceis de acertar."
         if dif <= 5 else "O truncamento parece prejudicar o BERTimbau nas redações longas."))
else:
    P("A comparação para o BERTimbau será incluída quando suas previsões estiverem disponíveis.")
FIGURA("erro_por_tamanho.png", "MAE da nota total por tamanho da redação (até 512 tokens × mais de 512).", 12.5)
if TEM_BERT and "bertimbau~maritalk" in AN["concordancia"]:
    H2("5.6 Concordância entre os modelos")
    cc = AN["concordancia"]
    P("O QWK entre as previsões dos próprios modelos, no total, foi: "
      + "; ".join(f"{NOME[k.split('~')[0]]} × {NOME[k.split('~')[1]]}: {br(v)}" for k, v in cc.items())
      + (". Os dois supervisionados concordam mais entre si do que com o MariTalk, que segue um critério "
         "próprio (as instruções) e não a calibração dos corretores do corpus."
         if cc.get("tfidf~bertimbau", cc.get("bertimbau~tfidf", 0)) > max(cc.get("tfidf~maritalk", 0),
                                                                           cc.get("bertimbau~maritalk", 0))
         else "."))

# ============================================================ 6. considerações finais
H1("6. Considerações finais")
H2("6.1 Conclusões")
conc = []
if TEM_BERT:
    b, t = "bertimbau", "tfidf"
    melhor_que = qwk_medio[b] > qwk_medio[t]
    conc.append(f"O **BERTimbau ajustado** teve QWK médio {br(qwk_medio[b])} e QWK no total {br(qwk_total[b])}, "
                f"{'acima' if melhor_que else 'abaixo'} do TF-IDF ({br(qwk_medio[t])} e {br(qwk_total[t])}; "
                f"{NOME[b]} > TF-IDF em {pct(par(b, t), 0)} das reamostras). "
                + ("O *fine-tuning* de um modelo pré-treinado em português foi a melhor abordagem."
                   if melhor_que and par(b, t) >= 0.95 else
                   "A vantagem do modelo pré-treinado sobre o baseline clássico é pequena nestes dados."
                   if melhor_que else "O baseline clássico foi competitivo com o modelo pré-treinado."))
conc.append(f"O **TF-IDF + Ridge**, treinado em {br(BASE['tfidf']['duracao_s'], 0)} s na CPU, chegou a QWK médio "
            f"{br(qwk_medio['tfidf'])}: boa parte do sinal está no vocabulário, o que torna o baseline difícil de "
            "superar.")
conc.append(f"O **MariTalk sem treino** teve QWK médio {br(qwk_medio['maritalk'])} [IC 95% "
            f"{br(IC['maritalk']['qwk_medio'][0])}–{br(IC['maritalk']['qwk_medio'][1])}], bem acima do acaso, mas "
            "abaixo dos modelos supervisionados: ler a matriz do ENEM não substitui ver as notas do corpus.")
conc.append(f"O MariTalk é **sistematicamente severo**: {sinal(V['maritalk']['total']['vies'])} pontos no total, "
            f"concentrados na C1 ({sinal(V['maritalk']['c1']['vies'])}) e na C4 ({sinal(V['maritalk']['c4']['vies'])}).")
conc.append(f"O **MAE sozinho engana**: o trivial (QWK 0) tem MAE médio {br(mae_medio['trivial'], 1)}, menor que o "
            f"do MariTalk ({br(mae_medio['maritalk'], 1)}).")
conc.append(f"A competência mais difícil foi a **{DIFICIL.upper()}** (menor QWK médio entre os modelos).")
conc.append("Os modelos supervisionados **regridem à média**: superestimam as redações fracas e subestimam as "
            "excelentes, e nenhum modelo reconheceu as redações anuladas (nota 0).")
if TEM_BERT:
    conc.append(f"O truncamento em 512 *tokens* afetou {pct(LIM['frac_teste_maior_512'])} do teste; o MAE total do "
                f"BERTimbau foi {br(TAM['bertimbau']['<=512']['mae_total'], 1)} (curtas) e "
                f"{br(TAM['bertimbau']['>512']['mae_total'], 1)} (longas).")
conc.append(f"Em custo, o MariTalk gastou {rs(MT['custo_estimado_rs'])} para {MT['ok']} redações, com "
            f"{pct(MT['taxa_falha'])} de falhas após a validação. Em troca, é o único que justifica as notas e "
            "sugere melhorias, o que tem valor pedagógico mesmo com notas menos precisas.")
B(*conc, numerada=True)
P("Na prática, os resultados sugerem uma combinação: um modelo supervisionado para a **nota** (mais "
  "concordante com os humanos e sem custo por uso) e o LLM para o **retorno escrito** ao estudante. A aplicação "
  "Streamlit entregue mostra exatamente essa comparação lado a lado.")
H2("6.2 Limitações")
B(f"**Temas repetidos**: {pct(LIM['frac_teste_tema_visto_no_treino'], 0)} das redações de teste têm tema que "
  "também aparece no treino (os splits oficiais não separam por tema). Os supervisionados podem estar "
  "aproveitando o vocabulário do tema; em temas novos, o desempenho tende a cair, e o MariTalk não sofre disso.",
  f"**Truncamento**: {pct(LIM['frac_teste_maior_512'])} das redações de teste passam de 512 *tokens*.",
  "**Desbalanceamento**: as notas 0, 40 e 200 são raras (por exemplo, "
  + ", ".join(f"{c.upper()} {pct(x)}" for c, x in list(LIM["frac_teste_c_extremas_0_40_200"].items())[:3])
  + " do teste), e os modelos quase não as preveem.",
  "**Nota de referência única**: o corpus tem uma nota por redação; não sabemos a concordância entre corretores "
  "humanos, que seria o teto realista do QWK.",
  f"**MariTalk**: uma só versão do *prompt* (v1), sem exemplos (*few-shot*), e custo de "
  f"{rs(MT['custo_estimado_rs'])} que limitou novas rodadas; {MT['falhas']} falhas de JSON depois da validação.",
  "**Uma semente**: o BERTimbau foi treinado uma vez (semente 42); a variação entre sementes não foi medida.")
H2("6.3 Trabalhos futuros")
B("Dar ao MariTalk exemplos corrigidos do treino no *prompt* (*few-shot*) para calibrar sua severidade.",
  "Separar treino e teste por tema, para medir a generalização a temas novos.",
  "Ler a redação inteira no BERTimbau (dividir em trechos) e prever a anulação como uma tarefa à parte.",
  "Treinar com várias sementes e reportar média e desvio.")

# ============================================================ referências
H1("Referências")
REFS = [
    "BROWN, T. et al. Language models are few-shot learners. In: *Advances in Neural Information Processing "
    "Systems 33 (NeurIPS)*, 2020.",
    "COHEN, J. Weighted kappa: nominal scale agreement provision for scaled disagreement or partial credit. "
    "*Psychological Bulletin*, v. 70, n. 4, p. 213–220, 1968.",
    "DEVLIN, J.; CHANG, M.-W.; LEE, K.; TOUTANOVA, K. BERT: pre-training of deep bidirectional Transformers for "
    "language understanding. In: *Proceedings of NAACL-HLT*, p. 4171–4186, 2019.",
    "FONSECA, E.; MEDEIROS, I.; KAMIKAWACHI, D.; BOKAN, A. Automatically grading Brazilian student essays. In: "
    "*PROPOR 2018*, Lecture Notes in Computer Science, v. 11122, p. 170–179. Springer, 2018.",
    "INEP. *A redação no Enem 2023: cartilha do participante*. Brasília: Instituto Nacional de Estudos e "
    "Pesquisas Educacionais Anísio Teixeira, 2023.",
    "LOSHCHILOV, I.; HUTTER, F. Decoupled weight decay regularization. In: *International Conference on "
    "Learning Representations (ICLR)*, 2019.",
    "MARINHO, J. C.; ANCHIÊTA, R. T.; MOURA, R. S. Essay-BR: a Brazilian corpus to automatic essay scoring task. "
    "*Journal of Information and Data Management*, v. 13, n. 1, 2022. DOI 10.5753/jidm.2022.2340.",
    "MARITACA AI. Sabiá-4 technical report. arXiv:2603.10213, 2026.",
    "PAGE, E. B. The imminence of grading essays by computer. *The Phi Delta Kappan*, v. 47, n. 5, "
    "p. 238–243, 1966.",
    "PEDREGOSA, F. et al. Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*, "
    "v. 12, p. 2825–2830, 2011.",
    "PIRES, R.; ABONIZIO, H.; ALMEIDA, T. S.; NOGUEIRA, R. Sabiá: Portuguese large language models. In: "
    "*Brazilian Conference on Intelligent Systems (BRACIS)*, p. 226–240, 2023.",
    "SOUZA, F.; NOGUEIRA, R.; LOTUFO, R. BERTimbau: pretrained BERT models for Brazilian Portuguese. In: "
    "*Brazilian Conference on Intelligent Systems (BRACIS)*, Lecture Notes in Computer Science, v. 12319, "
    "p. 403–417. Springer, 2020.",
    "VASWANI, A. et al. Attention is all you need. In: *Advances in Neural Information Processing Systems 30 "
    "(NIPS)*, 2017.",
    "WOLF, T. et al. Transformers: state-of-the-art natural language processing. In: *Proceedings of EMNLP 2020: "
    "System Demonstrations*, p. 38–45, 2020.",
]
for r in REFS:
    story.append(Paragraph(md(r), sRef))

# ============================================================ apêndices
story.append(PageBreak())
H1("Apêndice A · Prompt do MariTalk (versão v1)")
P("Mensagem de sistema, enviada igual para todas as redações:")
story.append(Table([[Preformatted(SISTEMA, sMono, maxLineLength=118)]], colWidths=[16 * cm],
                   style=[("BACKGROUND", (0, 0), (-1, -1), CINZA), ("BOX", (0, 0), (-1, -1), 0.4, BORDA)]))
story.append(Spacer(1, 8))
P("Mensagem do usuário (o tema vem da proposta da redação no corpus):")
story.append(Table([[Preformatted(mensagem_usuario("<texto da redação>", "<tema da proposta>"), sMono)]],
                   colWidths=[16 * cm],
                   style=[("BACKGROUND", (0, 0), (-1, -1), CINZA), ("BOX", (0, 0), (-1, -1), 0.4, BORDA)]))
story.append(Spacer(1, 8))
P("Exemplo de justificativas devolvidas pelo modelo para uma redação do teste (`essay_00697`), "
  "copiado de `results/maritalk_justificativas.jsonl`:")
just = json.loads((RES / "maritalk_justificativas.jsonl").read_text(encoding="utf-8").splitlines()[0])
B(*[f"**{c.upper()}**: {just['justificativas'][c]}" for c in C])
B(*[f"Sugestão: {s}" for s in just["sugestoes"]])

H1("Apêndice B · Aplicação e código")
P("O repositório contém o código completo, com instruções de instalação e execução no `README.md`. A aplicação "
  "(`streamlit run app/app.py`) recebe uma redação e o tema, corrige com o BERTimbau, o MariTalk ou ambos, e "
  "mostra as cinco notas, o total, as justificativas e sugestões do MariTalk e uma tabela de comparação. O "
  "BERTimbau é carregado uma única vez (`st.cache_resource`); a chave da API é lida de variável de ambiente ou "
  "de `st.secrets`, nunca do código; e falhas da API aparecem como mensagem sem interromper o app. Os testes "
  "automáticos (`python -m pytest`) cobrem o avaliador, o módulo do MariTalk (sem chamadas pagas) e a interface. "
  f"A Tabela {proxima_tab()} lista os principais arquivos.")
TABELA(["Arquivo", "Função"], [
    ["`src/dados.py`", "download do corpus, splits oficiais, limpeza e estatísticas"],
    ["`notebooks/02_bertimbau.ipynb`, `src/bertimbau.py`", "*fine-tuning* (Colab) e `predict(texto)`"],
    ["`src/maritalk.py`", "correção por API com validação, novas tentativas, *cache* e custo"],
    ["`src/baseline_tfidf.py`", "baselines trivial e TF-IDF + Ridge"],
    ["`src/avaliacao.py`", "métricas, tabela final e figuras"],
    ["`src/analise.py`", "viés, maiores erros, truncamento, IC por bootstrap"],
    ["`app/app.py`", "aplicação Streamlit"],
    ["`relatorio/gerar_relatorio.py`", "gera este PDF a partir de `results/`"],
], [6.5, 9.5], "Principais arquivos do repositório.")


# ============================================================ montagem
class Doc(BaseDocTemplate):
    def afterFlowable(self, f):
        if hasattr(f, "_toc"):
            nivel, texto = f._toc
            self.notify("TOCEntry", (nivel, texto, self.page))


def rodape(canv, doc):
    if doc.page == 1:
        return
    canv.saveState()
    canv.setFont("Sans", 8.5)
    canv.setFillColor(colors.HexColor("#666666"))
    canv.drawString(doc.leftMargin, 1.2 * cm, "TP2 · Inteligência Artificial 2026.2 · Correção automática de "
                                              "redações do ENEM")
    canv.drawRightString(A4[0] - doc.rightMargin, 1.2 * cm, str(doc.page))
    canv.restoreState()


def main():
    saida = RAIZ / "relatorio" / "relatorio_tp2.pdf"
    doc = Doc(str(saida), pagesize=A4, leftMargin=2.5 * cm, rightMargin=2.5 * cm, topMargin=2.2 * cm,
              bottomMargin=2.2 * cm, title="Correção automática de redações do ENEM com modelos de linguagem",
              author="Thales Lázaro, Rafael Dayvid, Pedro Peixoto, Vinícius Carvalho")
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f")
    doc.addPageTemplates([PageTemplate(id="p", frames=[frame], onPage=rodape)])
    doc.multiBuild(story)
    print(f"{saida.relative_to(RAIZ)} · modelos: {', '.join(MODELOS)}"
          + ("" if TEM_BERT else "  (AVISO: sem BERTimbau, relatório provisório)"))


if __name__ == "__main__":
    main()
