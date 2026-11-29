# Treino de tool-calling: as medições, sem o código

MEDIDO 2026-11-26. O código de treino foi **removido da árvore** em 2026-11-27
porque usava `torch` e CUDA, e o TREE §56 proíbe CUDA em qualquer lugar desta
árvore.

O que fica são os RESULTADOS, que são o que tem valor:

| métrica | base | com o adaptador |
|---|---|---|
| formato (`<tool_call>` parseável) | 16,7% | **47,5%** |
| acerto@1 (ferramenta certa) | 6,7% | 5,8% |

**O adaptador aprendeu a gramática e não a decisão.** `Read` caiu de 2/79 para
0/79: o modelo passou a emitir `Glob` para tudo — colapso de moda de
fine-tuning em dataset desbalanceado.

O diagnóstico completo, com o dataset (51.166 tool_calls reais da trilha WORM,
1.574 utilizáveis) e os três consertos pendentes, está em TREE.md §60 e §61.

Para reproduzir, o ambiente de treino tem de ser construído fora desta árvore,
com a política do §56 respeitada — ou seja, sem CUDA, o que exige uma build
que a stack hoje não tem.
