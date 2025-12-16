#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ponto de Entrada Principal - Modelo de Crescimento Bacteriano Estocástico
Autor: Luiz Tiago Wilcke

Este script demonstra todas as funcionalidades do modelo:
1. Simulação Monte Carlo
2. Análise estatística
3. Geração de animação
"""

import argparse
import sys
import os

# Adicionar diretório atual ao path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from parametros import (
    ParametrosSimulacao,
    criar_parametros_padrao,
    criar_parametros_infeccao_severa,
    imprimir_parametros
)
from modelo_ede import ModeloEDE, MetodoSolver, calcular_solucao_deterministica
from simulacao import (
    executar_simulacao_monte_carlo,
    plotar_resultados,
    comparar_metodos,
    calcular_probabilidade_extincao
)
from animacao import criar_animacao_simples, AnimadorCrescimentoBacteriano


def modo_simulacao(args) -> None:
    """Executa o modo de simulação Monte Carlo."""
    print("\n" + "=" * 70)
    print("SIMULAÇÃO MONTE CARLO - CRESCIMENTO DE STAPHYLOCOCCUS AUREUS")
    print("=" * 70)
    
    # Configurar parâmetros
    if args.severo:
        params = criar_parametros_infeccao_severa()
        print("\n[MODO: Infecção Severa]")
    else:
        params = criar_parametros_padrao()
        print("\n[MODO: Infecção Padrão]")
    
    # Ajustar parâmetros via linha de comando
    if args.trajetorias:
        params.num_trajetorias = args.trajetorias
    if args.tempo:
        params.tempo_final = args.tempo
    if args.volatilidade:
        params.volatilidade = args.volatilidade
    
    imprimir_parametros(params)
    
    # Executar simulação
    resultado = executar_simulacao_monte_carlo(params)
    
    # Análise
    calcular_probabilidade_extincao(resultado)
    
    # Plotar e salvar
    plotar_resultados(resultado, params, salvar_figura=True)


def modo_animacao(args) -> None:
    """Executa o modo de geração de animação."""
    print("\n" + "=" * 70)
    print("GERAÇÃO DE ANIMAÇÃO - VISUALIZAÇÃO DO CRESCIMENTO BACTERIANO")
    print("=" * 70)
    
    params = criar_parametros_padrao()
    params.tempo_final = 24.0 if not args.tempo else args.tempo
    params.volatilidade = 0.25
    
    imprimir_parametros(params)
    
    arquivo_saida = args.saida if args.saida else "crescimento_bacteriano.gif"
    
    animador = AnimadorCrescimentoBacteriano(
        params,
        fps=20,
        duracao_segundos=12
    )
    animador.criar_animacao(arquivo_saida)


def modo_comparacao(args) -> None:
    """Compara métodos numéricos Euler vs Milstein."""
    print("\n" + "=" * 70)
    print("COMPARAÇÃO DE MÉTODOS NUMÉRICOS")
    print("=" * 70)
    
    params = criar_parametros_padrao()
    params.num_trajetorias = 50  # Menos trajetórias para comparação rápida
    
    comparar_metodos(params)


def modo_demonstracao(args) -> None:
    """Executa uma demonstração completa do sistema."""
    print("\n" + "=" * 70)
    print("DEMONSTRAÇÃO COMPLETA DO MODELO DE CRESCIMENTO BACTERIANO")
    print("Autor: Luiz Tiago Wilcke")
    print("=" * 70)
    
    # 1. Mostrar parâmetros
    params = criar_parametros_padrao()
    params.num_trajetorias = 50
    params.tempo_final = 24.0
    
    print("\n[1/3] Parâmetros do modelo:")
    imprimir_parametros(params)
    
    # 2. Executar simulação
    print("\n[2/3] Executando simulação Monte Carlo...")
    resultado = executar_simulacao_monte_carlo(params)
    
    # 3. Análise estatística
    print("\n[3/3] Análise estatística:")
    pop_final = resultado.populacao[:, -1]
    print(f"  • População Inicial:    {params.populacao_inicial:.2e} UFC")
    print(f"  • População Final Média: {resultado.media[-1]:.2e} UFC")
    print(f"  • Variabilidade Final:   ±{resultado.desvio_padrao[-1]:.2e} UFC")
    print(f"  • Fator de Crescimento:  {resultado.media[-1]/params.populacao_inicial:.1f}x")
    
    calcular_probabilidade_extincao(resultado, limiar=100)
    
    # Plotar
    plotar_resultados(resultado, params, mostrar_trajetorias=5)
    
    print("\n" + "=" * 70)
    print("Demonstração concluída!")
    print("=" * 70)


def main():
    """Função principal com parser de argumentos."""
    parser = argparse.ArgumentParser(
        description="Modelo Estocástico de Crescimento de Staphylococcus aureus",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos de uso:
  python main.py demo                    # Demonstração completa
  python main.py simular                 # Simulação padrão
  python main.py simular --severo        # Simulação de infecção severa
  python main.py animar --saida video.gif # Gerar animação
  python main.py comparar                # Comparar métodos numéricos

Autor: Luiz Tiago Wilcke
        """
    )
    
    subparsers = parser.add_subparsers(dest='comando', help='Comandos disponíveis')
    
    # Subcomando: demo
    parser_demo = subparsers.add_parser('demo', help='Demonstração completa')
    parser_demo.set_defaults(func=modo_demonstracao)
    
    # Subcomando: simular
    parser_sim = subparsers.add_parser('simular', help='Executar simulação Monte Carlo')
    parser_sim.add_argument('--severo', action='store_true', 
                           help='Usar parâmetros de infecção severa')
    parser_sim.add_argument('--trajetorias', type=int, 
                           help='Número de trajetórias Monte Carlo')
    parser_sim.add_argument('--tempo', type=float, 
                           help='Tempo final de simulação (horas)')
    parser_sim.add_argument('--volatilidade', type=float, 
                           help='Volatilidade do ruído (0.1 - 0.5)')
    parser_sim.set_defaults(func=modo_simulacao)
    
    # Subcomando: animar
    parser_anim = subparsers.add_parser('animar', help='Gerar animação do crescimento')
    parser_anim.add_argument('--saida', type=str, default='crescimento_bacteriano.gif',
                            help='Nome do arquivo de saída')
    parser_anim.add_argument('--tempo', type=float, default=24.0,
                            help='Tempo de simulação (horas)')
    parser_anim.set_defaults(func=modo_animacao)
    
    # Subcomando: comparar
    parser_comp = subparsers.add_parser('comparar', 
                                        help='Comparar métodos Euler vs Milstein')
    parser_comp.set_defaults(func=modo_comparacao)
    
    args = parser.parse_args()
    
    if args.comando is None:
        # Sem argumentos: executar demo
        modo_demonstracao(args)
    else:
        args.func(args)


if __name__ == "__main__":
    main()
