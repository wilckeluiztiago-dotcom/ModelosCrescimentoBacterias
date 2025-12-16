# Modelo Estocástico de Crescimento Bacteriano

**Autor:** Luiz Tiago Wilcke

## Descrição

Simulação de crescimento de *Staphylococcus aureus* usando EDEs (Equações Diferenciais Estocásticas).

## Modelo Matemático

```
dN = r·N·(1 - N/K) dt + σ·N dW
```

- `N`: População (UFC)
- `r`: Taxa de crescimento (~1.4 h⁻¹)
- `K`: Capacidade de carga (10⁹ UFC)
- `σ`: Volatilidade (0.2)

## Instalação

```bash
pip install numpy matplotlib pillow
```

## Uso

```bash
# Demonstração
python main.py demo

# Simulação
python main.py simular

# Animação
python main.py animar
```

## Arquivos

- `parametros.py` - Constantes biológicas
- `modelo_ede.py` - Solvers (Euler-Maruyama, Milstein)
- `simulacao.py` - Monte Carlo
- `animacao.py` - Visualização
- `main.py` - CLI
