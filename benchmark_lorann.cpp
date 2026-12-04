#include "usearch_lorann/usearch/index_dense.hpp"
#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <string>
#include <filesystem>

using namespace std;
using namespace unum::usearch;

void evaluar(string nombre)
{
    string carpeta = "datasets/" + nombre;

    ifstream archivo(carpeta + "/datos.bin", ios::binary);
    ifstream archivoConsultas(carpeta + "/consultas.bin", ios::binary);
    ifstream consultas(carpeta + "/consultas.txt");
    ifstream reales(carpeta + "/vecinos_reales.txt");

    if(!archivo || !archivoConsultas || !consultas || !reales)
    {
        cout << "Error al abrir los archivos\n";
        return;
    }

    int n, d;
    int k = 50;
    int cantidad = 50;

    archivo.read((char*)&n, sizeof(int));
    archivo.read((char*)&d, sizeof(int));

    vector<float> datos((size_t)n * d);
    archivo.read((char*)datos.data(), datos.size() * sizeof(float));

    if(!archivo)
    {
        cout << "Error al leer los datos\n";
        return;
    }

    archivo.close();

    // Leer 50 consultas del test
    vector<float> datosConsultas((size_t)cantidad * d);
    archivoConsultas.read((char*)datosConsultas.data(), datosConsultas.size() * sizeof(float));

    if(!archivoConsultas)
    {
        cout << "Error al leer las consultas\n";
        return;
    }

    archivoConsultas.close();

    vector<int> indices(cantidad);
    vector<vector<int>> vecinos(cantidad, vector<int>(k));

    for(int i = 0; i < cantidad; i++)
    {
        consultas >> indices[i];

        for(int j = 0; j < k; j++)
            reales >> vecinos[i][j];
    }

    if(!consultas || !reales)
    {
        cout << "Error al leer los indices o vecinos reales\n";
        return;
    }

    // Parametros de LoRANN
    int L = 256;
    int r = 32;
    int w = 32;
    int t = 500;

    if(nombre == "sift")
    {
        L = 2048;
        r = 32;
        w = 64;
        t = 1000;
    }

    cout << "\n\tLoRANN - " << nombre << endl;
    cout << "Vectores: " << n << endl;
    cout << "Dimensiones: " << d << endl;
    cout << "L: " << L << endl;
    cout << "r: " << r << endl;
    cout << "w: " << w << endl;
    cout << "t: " << t << endl;

    // Tiempo de indizado
    auto inicio = chrono::steady_clock::now();

    index_dense_t index = index_dense_t::make(metric_punned_t(d, metric_kind_t::l2sq_k, scalar_kind_t::f32_k));

    if(!index.try_reserve(n))
    {
        cout << "Error al reservar memoria\n";
        return;
    }

    for(int i = 0; i < n; i++)
    {
        auto resultado = index.add(i, datos.data() + (size_t)i * d);

        if(!resultado)
        {
            cout << resultado.error.what() << endl;
            return;
        }

        if((i + 1) % 10000 == 0 || i + 1 == n)
            cout << "Insertados: " << i + 1 << "/" << n << endl;
    }

    // Construccion del indice LoRANN
    cout << "\nConstruyendo indice LoRANN..." << endl;

    index.build(L, r, w, t);

    auto fin = chrono::steady_clock::now();

    double indexing = chrono::duration<double>(fin - inicio).count();

    cout << "\nIndizado completado\n";

    filesystem::create_directories("resultados");

    ofstream csv("resultados/" + nombre + "_lorann.csv");
    ofstream txt("resultados/" + nombre + "_lorann_vecinos.txt");

    if(!csv || !txt)
    {
        cout << "Error al crear los resultados\n";
        return;
    }

    csv << "consulta,id,aciertos,recall,tiempo_ms\n";

    double recallTotal = 0;
    double tiempoTotal = 0;

    // Hacer 50 consultas
    for(int i = 0; i < cantidad; i++)
    {
        int id = indices[i];
        const float* q = datosConsultas.data() + (size_t)i * d;

        auto inicioQ = chrono::steady_clock::now();

        auto resultado = index.search(q, k);

        auto finQ = chrono::steady_clock::now();

        if(!resultado)
        {
            cout << resultado.error.what() << endl;
            return;
        }

        double tiempo = chrono::duration<double>(finQ - inicioQ).count();

        vector<int> encontrados;

        for(size_t j = 0; j < resultado.size() && encontrados.size() < k; j++)
            encontrados.push_back(resultado[j].member.key);

        int aciertos = 0;

        for(int vecino : encontrados)
        {
            if(find(vecinos[i].begin(), vecinos[i].end(), vecino) != vecinos[i].end())
                aciertos++;

            txt << vecino << " ";
        }

        txt << "\n";

        double recall = (double)aciertos / k;

        recallTotal += recall;
        tiempoTotal += tiempo;

        csv << i + 1 << "," << id << "," << aciertos << "," << recall << "," << tiempo * 1000 << endl;

        cout << "Consulta " << i + 1 << "/" << cantidad << " | Recall: " << recall << " | Tiempo: " << tiempo * 1000 << " ms\n";
    }

    double recallPromedio = recallTotal / cantidad;
    double tiempoPromedio = tiempoTotal / cantidad;
    double qps = cantidad / tiempoTotal;

    cout << fixed << setprecision(6);

    cout << "\n\tRESULTADOS LoRANN\n";
    cout << "Dataset: " << nombre << endl;
    cout << "Indexing: " << indexing << " s\n";
    cout << "Recall 50: " << recallPromedio << endl;
    cout << "Recall (%): " << recallPromedio * 100 << endl;
    cout << "Tiempo promedio: " << tiempoPromedio * 1000 << " ms\n";
    cout << "QPS: " << qps << endl;

    ofstream resumen("resultados/" + nombre + "_lorann_resumen.csv");

    resumen << "dataset,motor,indexing_s,recall,latencia_ms,qps,L,r,w,t\n";
    resumen << nombre << ",LoRANN," << indexing << "," << recallPromedio << "," << tiempoPromedio * 1000 << "," << qps << "," << L << "," << r << "," << w << "," << t << endl;
}

int main()
{
    int opcion;

    cout << "1. SIFT 1M\n";
    cout << "2. Fashion-MNIST\n";
    cout << "Que dataset?: ";
    cin >> opcion;

    if(opcion == 1)
        evaluar("sift");

    else if(opcion == 2)
        evaluar("fashion_mnist");
        
    else
        cout << "Opcion invalida\n";

    return 0;
}