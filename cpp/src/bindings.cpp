#include "finos/pricing.hpp"
#include <pybind11/pybind11.h>
namespace py=pybind11;
PYBIND11_MODULE(_native,m) {
    using namespace finos;
    py::class_<Contract>(m,"Contract").def(py::init<double,double,double,double,double,double,bool>());
    m.def("price",&price);
    m.def("digital",&digital);
    m.def("monte_carlo",[](const Contract& c,std::uint64_t n,std::uint64_t seed,bool anti,unsigned workers) {
        Estimate result;
        { py::gil_scoped_release release; result=monte_carlo(c,n,seed,anti,workers); }
        return py::make_tuple(result.value,result.standard_error);
    });
}
