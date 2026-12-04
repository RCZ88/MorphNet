//
// Created by clementzhao on 20/11/2026.
//

#include <iostream>

int main() {
    std::cout << "Hello World!" << std::endl;
    int n = 2;
    float e = 2.77374;
    std::cout << "value of N: " << n << "\nvalue of e: " << e  << std::endl;


    std::string name;
    std::cout << "whats ur name?: ";
    std::cin >> name;
    std::cout << "ur name is: IDIOT " << name << " Nigger\n";

    std::cout << "NOW ENTER UR FULL NAME: ";
    std::string fullName;
    std::getline(std::cin >> std::ws, fullName);


    auto add  = [](int x, int y) {
        return x+y;
    };
    auto substract = [](int& x, int& y)mutable {
        x -= y;
    };

    int a = 2, b = 3;
    substract(b, a);
    std::cout <<  "b:" << b << " a:" << a << std::endl;

    return 0;
}
