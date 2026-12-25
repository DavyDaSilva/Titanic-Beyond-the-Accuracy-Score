![Ilustração do navio Titanic contra o céu escuro do Atlântico](images/generated_image_1798155017_0.png)

### TITANIC — Além da Acurácia

**Um estudo de caso completo em Python sobre análise exploratória, classificação e avaliação transparente de modelos.**

> Um modelo classificou corretamente 80,4% dos passageiros do conjunto de teste, mas identificou apenas 1 dos 24 homens sobreviventes. A descoberta mais relevante não foi a acurácia geral, e sim o que ela escondia.

**Python · pandas · NumPy · scikit-learn · Matplotlib**

### Visão geral do projeto

| Dados | Tarefa de previsão | Modelo selecionado | Avaliação em teste |
|---|---|---|---|
| 891 registros de passageiros | Sobreviveu / não sobreviveu | Random Forest | 179 passageiros |

Este é um projeto educacional reproduzível que utiliza um conjunto real e público de dados de passageiros do Titanic. Ele investiga padrões observados de sobrevivência, compara três modelos e examina onde o modelo selecionado falha.

**Trata-se de classificação binária, não de análise de sobrevivência baseada em tempo até o evento.** Não se propõe aqui um sistema de decisão para emergências reais.

#### Navegue pelo estudo de caso

- [Perguntas](#perguntas)
- [Dados e procedência](#dados-e-procedência)
- [Descobertas visuais](#descobertas-visuais)
- [Metodologia](#metodologia)
- [Resultados](#resultados)
- [Interpretação do modelo](#interpretação-do-modelo)
- [Como executar o projeto](#como-executar-o-projeto)
- [Arquivos e resultados gerados](#arquivos-e-resultados-gerados)
- [Limitações](#limitações)
- [Referências e agradecimentos](#referências-e-agradecimentos)

### Perguntas

1. Como a sobrevivência observada varia conforme sexo registrado, classe do passageiro, idade e tamanho da família registrada?
2. As características dos passageiros permitem distinguir sobreviventes de não sobreviventes melhor do que um modelo de referência baseado na classe majoritária?
3. O desempenho geral de previsão esconde diferenças importantes entre grupos de passageiros?

O foco deste projeto de portfólio está no raciocínio claro, na reprodutibilidade, na prevenção de vazamento de dados e na comunicação dos resultados — não na otimização de posições em rankings.

### Dados e procedência

**Entrada:** `titanic.csv`, uma cópia local em CSV com **891 linhas e 15 colunas**.

- [Fonte pública do CSV: Titanic do Seaborn](https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv)
- [Contexto da competição original e documentação das variáveis: Kaggle](https://www.kaggle.com/competitions/titanic/data)

O arquivo de entrada fornecido foi obtido do CSV público do Seaborn durante este projeto. Trata-se de um conjunto de dados tabular, não de um banco de dados SQL ativo. O script dá preferência à cópia local fornecida e só faz o download da fonte documentada caso essa cópia não esteja presente.

Este conjunto representa uma parcela dos passageiros, não um censo de todas as pessoas a bordo. Seu esquema transformado é diferente do esquema dos arquivos originais do Kaggle. Este projeto não mistura o conjunto do Seaborn com registros de teste do Kaggle ou outros conjuntos sobre o Titanic.

#### Dicionário das principais variáveis

| Coluna | Significado | Tratamento |
|---|---|---|
| `survived` | Resultado: 0 = não sobreviveu; 1 = sobreviveu | Apenas variável-alvo |
| `pclass` | Classe da passagem: 1, 2 ou 3 | Entrada categórica |
| `sex` | Sexo registrado | Entrada categórica |
| `age` | Idade em anos | Entrada numérica; imputação pela mediana |
| `sibsp` | Irmãos e cônjuges registrados a bordo | Entrada numérica |
| `parch` | Pais e filhos registrados a bordo | Entrada numérica |
| `fare` | Valor registrado da passagem | Transformado com `log1p` |
| `embarked` | Código de embarque: C, Q ou S | Entrada categórica; imputação pela moda |

As demais colunas da fonte são mantidas na cópia de entrada, mas não são automaticamente incluídas no conjunto de variáveis do modelo.

#### Decisões sobre qualidade dos dados

| Observação | Decisão |
|---|---|
| 177 idades ausentes: 19,9% | Manter os registros, imputar dentro das partições de treino e adicionar um indicador de idade ausente |
| 688 valores de convés ausentes: 77,2% | Excluir o convés deste modelo de referência |
| 2 valores de embarque ausentes: 0,2% | Imputar pela moda dentro das partições de treino |
| 107 linhas aparentemente duplicadas | Manter: o esquema não possui identificadores dos passageiros, portanto atributos idênticos não comprovam que sejam a mesma pessoa |
| `alive` é uma representação textual do resultado | Excluir por meio de uma lista explícita de variáveis permitidas |

As verificações de validação confirmam que a variável-alvo binária está completa, que as classes de passageiros são válidas, que idades, tarifas e contagens familiares registradas não são negativas, que as contagens familiares estão completas e que os valores de sexo registrado são os esperados. Essas verificações não comprovam a exatidão histórica de todos os registros.

### Descobertas visuais

![Quatro gráficos mostrando a sobrevivência observada por sexo, classe, tamanho da família registrada e idade, com contagens de passageiros](images/01_survival_patterns.png)

**Três observações descritivas**

1. **Sexo registrado:** 233 das 314 passageiras sobreviveram, em comparação com 109 dos 577 passageiros homens — 74,2% contra 18,9%.
2. **Classe do passageiro:** A sobrevivência observada foi de 63,0% na primeira classe, 47,3% na segunda classe e 24,2% na terceira classe.
3. **Tamanho da família registrada:** Passageiros com famílias registradas de 2 a 4 pessoas tiveram taxa de sobrevivência de 57,9%, em comparação com 30,4% entre passageiros sozinhos e 16,1% em grupos de 5 ou mais.

O tamanho da família corresponde a `sibsp + parch + 1`. Essa medida não reconstrói completamente os grupos que viajavam juntos.

O gráfico de idade exclui as 177 idades desconhecidas. As faixas etárias foram definidas para a análise; o grupo de 60 anos ou mais contém apenas 26 registros.

**Limite da interpretação:** Essas são associações observadas. Elas não isolam efeitos causais de sexo, classe, idade ou tamanho da família.

### Metodologia

#### Variáveis do modelo

As nove entradas do modelo são `pclass`, `sex`, `age`, `sibsp`, `parch`, `embarked`, `family_size`, `age_missing` e `log_fare`.

- O tamanho da família combina os parentes registrados com o próprio passageiro.
- O indicador de idade ausente registra se a idade estava originalmente ausente.
- `log_fare = log1p(fare)` reduz a assimetria à direita da distribuição, preservando tarifas iguais a zero.
- Todas as variáveis criadas usam atributos do próprio registro; elas não aprendem estatísticas dos passageiros reservados para teste.

O modelo nunca recebe `survived` ou `alive` como entrada. Colunas redundantes, como `class` e `embark_town`, também são excluídas. Conceitualmente, as variáveis selecionadas descrevem atributos dos passageiros anteriores ao desastre; o conjunto reconstruído, porém, não comprova quando cada valor registrado se tornou disponível.

#### Pré-processamento

Um `ColumnTransformer` do scikit-learn é colocado dentro do `Pipeline` de cada modelo:

- Variáveis numéricas: imputação pela mediana, seguida de padronização.
- Variáveis categóricas: imputação pelo valor mais frequente, seguida de codificação one-hot com tratamento de categorias desconhecidas.

O pré-processamento é ajustado separadamente dentro de cada partição de treinamento da validação cruzada. A padronização é mantida em um pipeline compartilhado por consistência; o Random Forest não precisa dela.

#### Estratégia de validação

1. Dividir os dados rotulados em 712 registros de treinamento e 179 de teste, com estratificação pela variável-alvo e semente `42`.
2. Comparar um modelo de referência baseado na classe majoritária, uma regressão logística e um Random Forest usando validação cruzada estratificada de cinco partições apenas nos dados de treinamento.
3. Selecionar o modelo com a maior média de ROC-AUC na validação cruzada.
4. Ajustar esse modelo em todos os 712 registros de treinamento.
5. Avaliá-lo uma vez usando o limiar fixo de classificação `0.5`.
6. Diagnosticar erros e dependência das variáveis no conjunto de teste sem usar essas descobertas para reajustar o modelo.
7. Gerar gráficos descritivos da amostra completa depois de definir o modelo.

O Random Forest utiliza 300 árvores, profundidade máxima de 6 e tamanho mínimo de folha igual a 3. A regressão logística utiliza no máximo 2.000 iterações. Essas são configurações fixas de exemplo, não o resultado de uma busca exaustiva de hiperparâmetros.

### Resultados

![Comparação de três modelos por validação cruzada apenas no treinamento, mostrando médias de ROC-AUC e acurácia com desvios-padrão entre partições](images/02_model_comparison.png)

#### Validação cruzada apenas no treinamento

| Modelo | Acurácia | Precisão | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Referência: classe majoritária | 61,7% | 0,0% | 0,0% | 0,000 | 0,500 |
| Regressão logística | 78,8% | 74,6% | 68,5% | 0,713 | 0,857 |
| **Random Forest** | **82,0%** | **82,7%** | 67,4% | **0,741** | **0,871** |

O Random Forest foi selecionado pela média de ROC-AUC. A regressão logística apresentou recall ligeiramente maior. A precisão do modelo de referência é apresentada como zero por convenção, pois ele não prevê sobreviventes.

Os desvios-padrão entre as partições da validação cruzada são medidas descritivas de variabilidade, não intervalos de confiança nem prova de uma diferença estatisticamente significativa entre os modelos.

#### Modelo selecionado: desempenho no conjunto de teste

| Métrica | Valor |
|---|---:|
| Acurácia | 80,4% |
| Precisão | 85,4% |
| Recall de sobreviventes | 59,4% |
| F1 | 0,701 |
| ROC-AUC | 0,844 |
| Brier score | 0,140 |

**144 das 179 previsões estavam corretas.** No entanto, 28 sobreviventes reais foram classificados como não sobreviventes. O Brier score mede o erro das probabilidades previstas; sozinho, ele não estabelece que as probabilidades estejam calibradas.

![Matriz de confusão, curva ROC e recall de sobreviventes por sexo registrado no conjunto de teste](images/03_model_diagnostics.png)

#### A limitação que a acurácia geral não mostra

| Grupo | Passageiros no teste | Sobreviventes reais | Sobreviventes identificados | Recall |
|---|---:|---:|---:|---:|
| Mulheres | 61 | 45 | 40 | 88,9% |
| Homens | 118 | 24 | 1 | 4,2% |

O modelo prevê o resultado majoritário para a maioria dos passageiros homens e, por isso, deixa de identificar quase todos os sobreviventes homens no limiar fixo. Uma acurácia relativamente alta em um subgrupo não contradiz um recall muito baixo de sobreviventes: muitos passageiros desse grupo não sobreviveram.

Esta é uma descoberta de análise de erros, não uma explicação causal nem uma avaliação completa de equidade. As amostras dos subgrupos são pequenas. Não se deve ajustar limiares usando esses mesmos resultados de teste e continuar tratando o desempenho obtido como uma avaliação em teste não utilizado.

### Interpretação do modelo

![Importância por permutação mostrando a queda média da ROC-AUC no conjunto de teste após o embaralhamento das variáveis](images/04_feature_importance.png)

A importância por permutação avalia quanto a ROC-AUC diminui quando uma variável de entrada é embaralhada. O modelo ajustado depende mais fortemente do sexo registrado, seguido da classe do passageiro.

A figura utiliza 20 embaralhamentos por variável. As barras de erro mostram os desvios-padrão entre as repetições, não intervalos de confiança. Variáveis correlacionadas — incluindo `family_size`, `sibsp` e `parch` — podem compartilhar importância. Valores negativos próximos de zero não indicam efeitos causais protetores.

### Como executar o projeto

#### 1. Prepare o código e os arquivos

Salve o código Python completo fornecido com este projeto como `titanic_project.py`. Mantenha-o ao lado de `titanic.csv` na pasta do projeto. O código corresponde à célula Python expansível que começa com **TITANIC: BEYOND THE ACCURACY SCORE**, não às células exploratórias anteriores.

O código foi executado neste projeto. Não há um arquivo `.py` para download incluído: copie o código fornecido para seu editor. O README, o CSV de entrada, as tabelas CSV derivadas e as imagens são fornecidos como arquivos.

#### 2. Instale as dependências da análise

Execute em um ambiente virtual com uma versão do Python compatível com estas versões fixadas dos pacotes:

```bash
python -m pip install numpy==1.26.4 pandas==2.2.3 scikit-learn==1.5.2 matplotlib==3.9.2
```

Essas versões documentam o ambiente utilizado na execução, mas não garantem funcionamento em todos os sistemas operacionais. Não é necessária GPU nem autenticação no Kaggle para acessar a fonte pública de CSV documentada.

#### 3. Execute a análise

Abra um terminal na pasta do projeto:

```bash
python titanic_project.py
```

O script valida os dados, compara os modelos, avalia o modelo selecionado, exibe os resultados e salva os quatro gráficos e as dez tabelas CSV derivadas descritos abaixo. Arquivos de saída existentes com os mesmos nomes serão sobrescritos. Ele não recria a capa artística, não salva um modelo para implantação e não faz uma submissão ao Kaggle.

Se o arquivo local de entrada não estiver presente, será necessário ter acesso à internet. A fonte remota pode mudar; mantenha o CSV local fornecido para reproduzir esta versão dos dados.

#### 4. Publique o estudo de caso

Coloque este `README.md`, o código Python copiado, o conjunto de dados — sujeito aos termos aplicáveis — e os cinco arquivos de imagem juntos na raiz do repositório. As referências às imagens são relativas, portanto mantenha os nomes exatos dos arquivos. As tabelas CSV analíticas também podem ser incluídas no repositório para que outras pessoas examinem os resultados sem executar o código novamente.

### Arquivos e resultados gerados

#### Arquivos do projeto

| Arquivo | Finalidade |
|---|---|
| `README.md` | Este estudo de caso |
| `titanic_project.py` | Código Python a ser salvo a partir da célula fornecida |
| `titanic.csv` | Cópia do conjunto público: 891 linhas e 15 colunas |
| `generated_image_1798155017_0.png` | Ilustração de capa gerada por IA |

#### Imagens analíticas reproduzíveis

| Arquivo | Conteúdo |
|---|---|
| `01_survival_patterns.png` | Quatro comparações descritivas com tamanhos das amostras |
| `02_model_comparison.png` | Resultados da validação cruzada apenas no treinamento |
| `03_model_diagnostics.png` | Matriz de confusão, curva ROC e recall por subgrupo no teste |
| `04_feature_importance.png` | Importância por permutação no conjunto de teste |

#### Dez tabelas CSV derivadas

| Arquivo | Conteúdo |
|---|---|
| `data_quality.csv` | Quantidades e proporções de valores ausentes |
| `cv_results.csv` | Médias e desvios-padrão entre partições da validação cruzada |
| `test_metrics.csv` | Métricas do modelo selecionado no conjunto de teste |
| `test_predictions.csv` | Previsões, probabilidades, resultado real e campos de subgrupo do teste |
| `subgroup_metrics.csv` | Tamanhos dos grupos, números de sobreviventes, acurácia e recall |
| `permutation_importance.csv` | Quedas médias de ROC-AUC e desvios-padrão dos embaralhamentos |
| `survival_by_sex.csv` | Contagens, sobreviventes e taxas observadas de sobrevivência |
| `survival_by_pclass.csv` | Contagens, sobreviventes e taxas observadas de sobrevivência |
| `survival_by_family_group.csv` | Contagens, sobreviventes e taxas observadas de sobrevivência |
| `survival_by_age_group.csv` | Contagens, sobreviventes e taxas observadas de sobrevivência para idades conhecidas |

`source_row_index`, no arquivo de previsões, refere-se à posição da linha nesta cópia do CSV, começando em zero. Não é um identificador histórico de passageiro. Os CSVs de resumo da sobrevivência usam `count`, `sum` e `mean` para representar, respectivamente, o tamanho do grupo, o número de sobreviventes e a taxa de sobrevivência.

### Limitações

- A amostra não inclui todas as pessoas a bordo.
- A ausência de registros de idade e convés pode refletir processos de registro não aleatórios.
- O tamanho da família é uma aproximação incompleta das relações entre as pessoas que viajavam juntas.
- Os resultados dos passageiros podem ser dependentes entre si. Este esquema não possui nomes nem passagens para construir grupos de viagem confiáveis; não se afirma que houve validação com separação por grupos.
- Uma única divisão aleatória de teste não representa toda a incerteza da avaliação.
- Não há garantia de probabilidades calibradas, análise causal formal nem busca exaustiva de hiperparâmetros.
- O modelo escolhido apresenta diferenças consideráveis de recall entre subgrupos.
- A interpretação do conjunto de teste não deve ser usada para ajustes iterativos enquanto se afirma que o teste final permaneceu intocado.
- Esta é uma análise histórica e educacional, não um sistema para decisões reais de sobrevivência.

### Reconstruindo o projeto do zero

1. Carregue os dados e explique a variável-alvo e as oito principais variáveis de origem.
2. Reproduza a auditoria de valores ausentes e explique por que registros aparentemente duplicados são mantidos.
3. Crie a divisão estratificada antes da seleção do modelo.
4. Explore os dados de treinamento e formule uma pergunta para cada gráfico.
5. Recrie as nove variáveis selecionadas ou construídas.
6. Coloque o pré-processamento dentro dos pipelines.
7. Execute o modelo de referência da classe majoritária antes dos modelos mais complexos.
8. Compare os modelos com validação cruzada usando apenas o treinamento.
9. Avalie o modelo selecionado e explique cada célula da matriz de confusão.
10. Examine o recall por subgrupo e registre as limitações antes de escrever o resultado de destaque.

### Referências e agradecimentos

- [CSV do Titanic do Seaborn](https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv): fonte dos dados efetivamente utilizados neste projeto.
- [Documentação do Titanic no Kaggle](https://www.kaggle.com/competitions/titanic/data): contexto da competição original e definições das variáveis.
- [agconti/kaggle-titanic](https://github.com/agconti/kaggle-titanic/): referência para apresentar um tutorial completo e legível sobre o Titanic, incluindo exploração dos dados, modelagem e avaliação.
- [jebish/titanic-ml](https://github.com/jebish/titanic-ml): referência para separar as responsabilidades de carregamento, pré-processamento, treinamento e avaliação.

Os repositórios de referência foram consultados em busca de ideias de organização e fluxo de trabalho; seu código não foi copiado para esta implementação e seus resultados de desempenho não são apresentados como resultados deste projeto. Essas referências são exemplos, não uma classificação universal dos melhores projetos sobre o Titanic.

**Integridade visual:** A capa é uma ilustração artística gerada por IA, não uma fotografia de arquivo. As quatro imagens analíticas foram geradas em Python a partir do conjunto de dados fornecido e dos resultados dos modelos deste projeto. Nenhum valor simulado nos gráficos é apresentado como observação real.

**Transparência no aprendizado:** Este exemplo completo foi preparado com assistência de IA como implementação de referência para uma reconstrução independente. Não o apresente como pesquisa independente realizada por você sem antes compreender e reproduzir o trabalho.

**Termos:** Os dados de origem e materiais de terceiros mantêm seus termos aplicáveis. Este README não concede uma nova licença sobre eles.
