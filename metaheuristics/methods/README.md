# Métodos UFAP

Cada função `search(ev, rng, ...)` executa uma busca individual. Os parâmetros padrão são lidos pela interface de experimentos e registrados no manifesto. O operador usa `ev.space` para mapear posições da matriz completa e `ev.evaluate(plano, fase)` em toda chamada de WQI. `ev.check()` interrompe etapas internas. `StopSearch` é capturada na fronteira da execução, preservando a melhor solução copiada. A representação binária abrange todos os pares célula e tipo elegíveis.

A e B correspondem a ILS e GRASP. C e D correspondem a BRKGA e PSO. Os adaptadores `run_*` atendem ao menu. A fila, o controle das threads e os arquivos pertencem ao executor comum. Não abra outro pool nem semeie um gerador global dentro dos operadores. Para acrescentar um método, registre sua função em `metaheuristics.experiments.METHODS` e teste limites, conversão, última melhoria e retomada.

O campo legado `source_hex_ids` recebe os destinos elegíveis. No CSV de tempos, `source_h3_id` continua identificando o pedestre. A seleção de referências está em `references.py`. Consulte SCIENTIFIC_DECISIONS.md para as diferenças em relação ao commit-base.
