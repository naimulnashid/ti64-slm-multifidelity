#include "fvCFD.H"
#include "timeSelector.H"
#include <algorithm>

int main(int argc, char *argv[])
{
    argList::addOption("Tm", "scalar", "Liquidus temperature in K (default 1928.15)");
    argList::addOption("Ts", "scalar", "Solidus temperature in K (default 1878.15)");
    argList::addOption("zTop", "scalar", "Top surface Z in m (default 0.0005)");
    #include "setRootCase.H"
    #include "createTime.H"

    instantList timeDirs = timeSelector::select0(runTime, args);
    runTime.setTime(timeDirs.last(), timeDirs.size() - 1);
    #include "createMesh.H"

    scalar Tm = 1928.15, Ts = 1878.15, zTop = 0.0005;
    args.readIfPresent("Tm", Tm);
    args.readIfPresent("Ts", Ts);
    args.readIfPresent("zTop", zTop);

    volScalarField T(IOobject("T", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE), mesh);
    const vectorField& C = mesh.C();

    double x0L=GREAT, x1L=-GREAT, y0L=GREAT, y1L=-GREAT, z0L=GREAT, tMax=0.0;
    double y0S=GREAT, y1S=-GREAT, z0S=GREAT;
    bool anyL=false, anyS=false;

    forAll(C, i)
    {
        tMax = std::max(tMax, double(T[i]));
        if (T[i] >= Tm)
        {
            anyL = true;
            x0L = std::min(x0L, double(C[i].x())); x1L = std::max(x1L, double(C[i].x()));
            y0L = std::min(y0L, double(C[i].y())); y1L = std::max(y1L, double(C[i].y()));
            z0L = std::min(z0L, double(C[i].z()));
        }
        if (T[i] >= Ts)
        {
            anyS = true;
            y0S = std::min(y0S, double(C[i].y())); y1S = std::max(y1S, double(C[i].y()));
            z0S = std::min(z0S, double(C[i].z()));
        }
    }

    scalar tSideMax = 0.0, tBotMax = 0.0;
    forAll(T.boundaryField(), pI)
    {
        const word& pName = mesh.boundaryMesh()[pI].name();
        if (pName == "sides") tSideMax = max(T.boundaryField()[pI]);
        if (pName == "bottom") tBotMax = max(T.boundaryField()[pI]);
    }

    Info << "MELT_RES"
         << " Tmax=" << tMax
         << " W_liq=" << (anyL ? (y1L - y0L)*1e6 : 0.0)
         << " D_liq=" << (anyL ? (zTop - z0L)*1e6 : 0.0)
         << " L_liq=" << (anyL ? (x1L - x0L)*1e6 : 0.0)
         << " W_sol=" << (anyS ? (y1S - y0S)*1e6 : 0.0)
         << " D_sol=" << (anyS ? (zTop - z0S)*1e6 : 0.0)
         << " Tside=" << tSideMax
         << " Tbot=" << tBotMax << endl;

    return 0;
}
