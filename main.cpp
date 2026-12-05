#include "Matrix.hpp"
#include <iostream>
#include <vector>
using namespace std;

int main(){
    Matrix a = Matrix(5,5);
    Matrix b = Matrix (5,5);

    a.modify_row(0, {1, 5, 3, 9, 2});
    a.modify_row(1, {4, 8, 6, 0, 7});
    a.modify_row(2, {-3, 11, 2, 5, 1});
    a.modify_row(3, {9, 4, 0, 6, 8});
    a.modify_row(4, {2, -1, 7, 3, 5});

    b.modify_row(0, {6, 2, 8, 1, 4});
    b.modify_row(1, {3, 7, 0, 5, 9});
    b.modify_row(2, {10, -2, 4, 8, 3});
    b.modify_row(3, {5, 1, 7, 2, 6});
    b.modify_row(4, {0, 9, 3, 4, 11});

    cout << a-b;
}