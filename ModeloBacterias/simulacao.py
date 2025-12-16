#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo de Simulação Monte Carlo para Crescimento Bacteriano
Autor: Luiz Tiago Wilcke

Executa múltiplas simulações e gera análises estatísticas.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple
import time

from parametros import (
    ParametrosSimulacao, 
    criar_parametros_padrao,
    criar_parametros_infeccao_severa,
    imprimir_parametros
)
from modelo_ede import (
    ModeloEDE, 
    MetodoSolver, 
    ResultadoSimulacao,
    calcular_solucao_deterministica
)


def executar_simulacao_monte_carlo(
    parametros: ParametrosSimulacao,
    metodo: MetodoSolver = MetodoSolver.MILSTEIN
) -> ResultadoSimulacao:
    """
    Executa uma simulação Monte Carlo completa.
    
    Args:
        parametros: Parâmetros da simulação
        metodo: Método numérico (Euler-Maruyama ou Milstein)
    
    Returns:
        ResultadoSimulacao com todas as trajetórias e estatísticas
    """
    print(f"\nIniciando simulação Monte Carlo com {parametros.num_trajetorias} trajetórias...")
    print(f"Método: {metodo.value}")
    
    inicio = time.time()
    
    modelo = ModeloEDE(parametros)
    resultado = modelo.simular(metodo)
    
    fim = time.time()
    print(f"Simulação concluída em {fim - inicio:.2f} segundos.")
    
    return resultado


def plotar_resultados(
    resultado: ResultadoSimulacao,
    parametros: ParametrosSimulacao,
    titulo: str = "Crescimento Bacteriano Estocástico",
    mostrar_trajetorias: int = 10,
    salvar_figura: bool = True
) -> None:
    """
    Plota os resultados da simulação.
    
    Args:
        resultado: Resultado da simulação Monte Carlo
        parametros: Parâmetros usados
        titulo: Título do gráfico
        mostrar_trajetorias: Número de trajetórias individuais a mostrar
        salvar_figura: Se True, salva a figura em arquivo
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(titulo, fontsize=14, fontweight='bold')
    
    tempo = resultado.tempo
    
    # === Gráfico 1: Trajetórias individuais ===
    ax1 = axes[0, 0]
    for i in range(min(mostrar_trajetorias, resultado.populacao.shape[0])):
        ax1.plot(tempo, resultado.populacao[i], alpha=0.5, linewidth=0.8)
    ax1.set_xlabel("Tempo (horas)")
    ax1.set_ylabel("População (UFC)")
    ax1.set_title(f"Trajetórias Individuais (n={mostrar_trajetorias})")
    ax1.set_yscale('log')
    ax1.grid(True, alpha=0.3)
    
    # === Gráfico 2: Média com banda de confiança ===
    ax2 = axes[0, 1]
    ax2.fill_between(
        tempo, resultado.percentil_5, resultado.percentil_95,
        alpha=0.3, color='blue', label='IC 90%'
    )
    ax2.plot(tempo, resultado.media, 'b-', linewidth=2, label='Média Estocástica')
    
    # Solução determinística para comparação
    _, pop_det = calcular_solucao_deterministica(parametros)
    ax2.plot(tempo, pop_det, 'r--', linewidth=2, label='Solução Determinística')
    
    ax2.set_xlabel("Tempo (horas)")
    ax2.set_ylabel("População (UFC)")
    ax2.set_title("Média ± Intervalo de Confiança (90%)")
    ax2.set_yscale('log')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # === Gráfico 3: Histograma da população final ===
    ax3 = axes[1, 0]
    populacao_final = resultado.populacao[:, -1]
    ax3.hist(populacao_final, bins=30, edgecolor='black', alpha=0.7, color='green')
    ax3.axvline(np.mean(populacao_final), color='red', linestyle='--', 
                label=f'Média: {np.mean(populacao_final):.2e}')
    ax3.set_xlabel("População Final (UFC)")
    ax3.set_ylabel("Frequência")
    ax3.set_title(f"Distribuição da População em t={parametros.tempo_final}h")
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # === Gráfico 4: Coeficiente de variação ao longo do tempo ===
    ax4 = axes[1, 1]
    cv = resultado.desvio_padrao / resultado.media * 100  # Em porcentagem
    ax4.plot(tempo, cv, 'purple', linewidth=2)
    ax4.set_xlabel("Tempo (horas)")
    ax4.set_ylabel("Coeficiente de Variação (%)")
    ax4.set_title("Variabilidade Relativa ao Longo do Tempo")
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])  # Deixar espaço para suptitle
    plt.subplots_adjust(hspace=0.35, wspace=0.25)  # Aumentar espaçamento entre subplots
    
    if salvar_figura:
        nome_arquivo = "resultados_simulacao.png"
        plt.savefig(nome_arquivo, dpi=150, bbox_inches='tight')
        print(f"Figura salva em: {nome_arquivo}")
    
    plt.show()


def comparar_metodos(parametros: ParametrosSimulacao) -> None:
    """
    Compara os resultados dos métodos Euler-Maruyama e Milstein.
    """
    print("\n" + "=" * 60)
    print("COMPARAÇÃO DE MÉTODOS NUMÉRICOS")
    print("=" * 60)
    
    # Usar mesma semente para comparação justa
    np.random.seed(parametros.semente_aleatoria)
    resultado_euler = executar_simulacao_monte_carlo(
        parametros, MetodoSolver.EULER_MARUYAMA
    )
    
    np.random.seed(parametros.semente_aleatoria)
    resultado_milstein = executar_simulacao_monte_carlo(
        parametros, MetodoSolver.MILSTEIN
    )
    
    # Comparar estatísticas finais
    pop_final_euler = resultado_euler.populacao[:, -1]
    pop_final_milstein = resultado_milstein.populacao[:, -1]
    
    print("\nEstatísticas da População Final:")
    print(f"  Euler-Maruyama - Média: {np.mean(pop_final_euler):.2e}, "
          f"Desvio: {np.std(pop_final_euler):.2e}")
    print(f"  Milstein       - Média: {np.mean(pop_final_milstein):.2e}, "
          f"Desvio: {np.std(pop_final_milstein):.2e}")


def calcular_probabilidade_extincao(
    resultado: ResultadoSimulacao,
    limiar: float = 1.0
) -> float:
    """
    Calcula a probabilidade de extinção da população bacteriana.
    
    Args:
        resultado: Resultado da simulação
        limiar: Limiar abaixo do qual considera-se extinção (UFC)
    
    Returns:
        Probabilidade de extinção (0 a 1)
    """
    populacao_final = resultado.populacao[:, -1]
    num_extincoes = np.sum(populacao_final < limiar)
    probabilidade = num_extincoes / len(populacao_final)
    
    print(f"\nProbabilidade de Extinção (N < {limiar} UFC): {probabilidade * 100:.2f}%")
    return probabilidade


# =============================================================================
# EXECUÇÃO PRINCIPAL
# =============================================================================

if __name__ == "__main__":
    # Criar parâmetros
    params = criar_parametros_padrao()
    imprimir_parametros(params)
    
    # Executar simulação
    resultado = executar_simulacao_monte_carlo(params)
    
    # Calcular probabilidade de extinção
    calcular_probabilidade_extincao(resultado)
    
    # Plotar resultados
    plotar_resultados(resultado, params)
