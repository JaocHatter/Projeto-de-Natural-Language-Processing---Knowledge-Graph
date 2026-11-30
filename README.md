# Extração de Entidades Clínicas e Construção de um Grafo de Conhecimento a partir de Relatos de Caso
# Clinical Entity Extraction and Knowledge Graph Construction from Case Reports

## Equipe

| Nome | RA |
|---|---|
| Andrés Rodas | 277562 |
| Jared Orihuela | 276961 |
| Emanuel Ricasca | 197934 |
| Diego Monzón | 268799 |
| Fernando Nagano Foschiera | 281183 |

## Apresentação

Este projeto nasceu na disciplina de Processamento de Línguas Naturais da Unicamp, oferecida no
segundo semestre de 2026. Seu objetivo é extrair entidades e relações clínicas de relatos de caso
(MultiCaRe/PubMed Central) e organizá-las em um grafo de conhecimento.

## Entregas

| Entrega | Pasta | Conteúdo |
|---|---|---|
| Projeto 1 | [`project1`](project1/) | Extração baseada em regras: entidades via vocabulário UMLS, relações por CRF com pesos definidos à mão e grafo de conhecimento. |
| Projeto 2 | [`project2`](project2/) | Extensão com técnicas estatísticas e de aprendizado de máquina clássico (n-gramas, PMI, regressão logística), comparada com as regras do Projeto 1. |
| Projeto 3 | [`project3`](project3/) | Entrega final: modelos de linguagem combinados com as regras e o classificador (extração de relações, entidades e quebra de sentenças), o MACCROBAT como segunda fonte e o Paciente Virtual, uma aplicação de ensino construída sobre o grafo. |
