#include "derivws/pricing.hpp"
#include <pybind11/pybind11.h>
namespace py=pybind11;
PYBIND11_MODULE(_native,m) {
    using namespace derivws;
    py::class_<Contract>(m,"Contract").def(py::init<double,double,double,double,double,double,bool>());
    m.def("price",&price);
    m.def("digital",&digital);
    m.def("monte_carlo",[](const Contract& c,std::uint64_t n,std::uint64_t seed,bool anti,unsigned workers) {
        Estimate result;
        { py::gil_scoped_release release; result=monte_carlo(c,n,seed,anti,workers); }
        return py::make_tuple(result.value,result.standard_error);
    });
    m.def("heston_monte_carlo",[](const Contract& c,double kappa,double theta,double xi,double rho,double v0,
                                  unsigned steps,std::uint64_t n,std::uint64_t seed,unsigned workers) {
        Estimate result;
        const HestonParameters h{kappa,theta,xi,rho,v0};
        { py::gil_scoped_release release; result=heston_monte_carlo(c,h,steps,n,seed,workers); }
        return py::make_tuple(result.value,result.standard_error);
    });
    m.def("geometric_asian",&geometric_asian);
    m.def("asian_monte_carlo",[](const Contract& c,unsigned fixings,std::uint64_t n,std::uint64_t seed,unsigned workers,
                                 bool control) {
        Estimate result;
        { py::gil_scoped_release release; result=asian_monte_carlo(c,fixings,n,seed,workers,control); }
        return py::make_tuple(result.value,result.standard_error);
    });
}
