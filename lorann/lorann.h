#pragma once

#include <vector>
#include <utility>

using std::vector;
using std::pair;

// 2 formas de comparar vectores: l2 = distancia euclidiana al cuadrado, ip = producto interno
enum class Metrica { L2, IP };

// producto interno de dos vectores de tamaño d
inline float producto(const float* a, const float* b, int d)
{
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    const float* fin = a + d - d % 4;

    for(; a < fin; a += 4, b += 4)
    {
        s0 += a[0] * b[0];
        s1 += a[1] * b[1];
        s2 += a[2] * b[2];
        s3 += a[3] * b[3];
    }

    for(int i = 0; i < d % 4; i++)
        s0 += a[i] * b[i];

    return (s0 + s1) + (s2 + s3);
}

// distancia euclidiana al cuadrado entre dos vectores de tamaño d
inline float distancia2(const float* a, const float* b, int d)
{
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    const float* fin = a + d - d % 4;

    for(; a < fin; a += 4, b += 4)
    {
        float t0 = a[0] - b[0], t1 = a[1] - b[1], t2 = a[2] - b[2], t3 = a[3] - b[3];
        s0 += t0 * t0;
        s1 += t1 * t1;
        s2 += t2 * t2;
        s3 += t3 * t3;
    }

    for(int i = 0; i < d % 4; i++)
    {
        float t = a[i] - b[i];
        s0 += t * t;
    }

    return (s0 + s1) + (s2 + s3);
}

struct Grupo
{
    vector<int> ids;    // identificadores de los vectores que pertenecen al grupo
    vector<float> A;    // primera matriz del modelo de rango reducido
    vector<float> B;    // segunda matriz
    vector<float> sq;   // norma al cuadrado de cada vector del grupo
    int r = 0;      // rango que se utilizo en el grupo
};

class LoRANN
{
    int L;  // cantidad de grupos
    int r;  // rango maximo de las matrices del modelo reducido
    int w_train;    // cantidad centroides cercanos usados para entrenar el modelo de rango reducido
    int iter_kmeans;    // iteraciones de kmeans
    int muestra_kmeans;     // cantidad de puntos por grupo para entrenar kmeans
    int iter_potencia;      // iteraciones del metodo de potencia
    unsigned semilla;

    const float* datos = nullptr;
    int n = 0;      // cantidad vectores
    int d = 0;      // dimensiones cada vector
    Metrica metrica = Metrica::L2;

    vector<float> centros;      // guarda centroides
    vector<float> centros_sq;   // guarda normas al cuadrado de centroides
    vector<Grupo> grupos;

    public:
        LoRANN(int L_ = 256, int r_ = 32, int w_train_ = 3, int iter_kmeans_ = 10, int muestra_kmeans_ = 128, int iter_potencia_ = 5, unsigned semilla_ = 42)
        {
            L = L_;
            r = r_;
            w_train = w_train_;
            iter_kmeans = iter_kmeans_;
            muestra_kmeans = muestra_kmeans_;
            iter_potencia = iter_potencia_;
            semilla = semilla_;
        }

        void cargar(const float* datos_, int n_, int d_, Metrica m)
        {
            datos = datos_;
            n = n_;
            d = d_;
            metrica = m;
        }

        void agrupar();
        vector<int> elegir_grupos(const float* q, int w);
        void entrenar_resumenes();
        vector<pair<float, int>> puntuar(const float* q, const vector<int>& cercanos, int t);
        vector<pair<int, float>> rerankear(const float* q, const vector<pair<float, int>>& cand, int k);

        void construir(const float* datos_, int n_, int d_, Metrica m);
        vector<pair<int, float>> buscar(const float* q, int k, int w, int t);

        const vector<float>& get_centros() { return centros; }
        const vector<Grupo>& get_grupos() { return grupos; }
        int get_L() { return L; }
};