#include "fvCFD.H"
#include "timeSelector.H"
#include <vector>
#include <cmath>
#include <algorithm>

int main(int argc, char *argv[])
{
    timeSelector::addOptions();
    argList::addOption("Tm", "scalar", "Liquidus T in K (default 1933)");
    argList::addOption("Ts", "scalar", "Solidus T in K (default 1878)");
    argList::addOption("zSub", "scalar", "Substrate top Z in m (default 320e-6)");
    argList::addOption("yCen", "scalar", "Track centerline Y in m (default 270e-6)");
    argList::addOption("xMin", "scalar", "Steady zone X start in m (default 180e-6)");
    argList::addOption("xMax", "scalar", "Steady zone X end in m (default 340e-6)");
    #include "setRootCase.H"
    #include "createTime.H"

    instantList timeDirs = timeSelector::select0(runTime, args);
    #include "createMesh.H"

    scalar Tm = 1933.0, Ts = 1878.0, zSub = 320e-6, yCen = 270e-6, xMin = 180e-6, xMax = 340e-6;
    args.readIfPresent("Tm", Tm);
    args.readIfPresent("Ts", Ts);
    args.readIfPresent("zSub", zSub);
    args.readIfPresent("yCen", yCen);
    args.readIfPresent("xMin", xMin);
    args.readIfPresent("xMax", xMax);

    const vectorField& C = mesh.C();
    const scalarField& V = mesh.V();
    std::vector<bool> everMeltL(mesh.nCells(), false);
    std::vector<bool> everMeltS(mesh.nCells(), false);
    std::vector<double> frameLens;
    double peakInstVol = 0.0, globalTmax = 0.0;

    forAll(timeDirs, tI)
    {
        runTime.setTime(timeDirs[tI], tI);
        if (runTime.value() <= 0.0) continue;

        volScalarField T(IOobject("T", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE), mesh);
        volScalarField alphaM(IOobject("alpha.metal", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE), mesh);

        double instVol = 0.0, fx0 = GREAT, fx1 = -GREAT, fy0 = GREAT, fy1 = -GREAT, fz0 = GREAT;
        forAll(C, i)
        {
            const double am = alphaM[i];
            globalTmax = std::max(globalTmax, double(T[i]));
            if (am >= 0.5 && T[i] >= Tm)
            {
                everMeltL[i] = true;
                instVol += V[i];
                fx0 = std::min(fx0, double(C[i].x()));
                fx1 = std::max(fx1, double(C[i].x()));
                fy0 = std::min(fy0, double(C[i].y()));
                fy1 = std::max(fy1, double(C[i].y()));
                fz0 = std::min(fz0, double(C[i].z()));
            }
            if (am >= 0.5 && T[i] >= Ts) everMeltS[i] = true;
        }
        peakInstVol = std::max(peakInstVol, instVol * 1e18);
        if (instVol > 0.0)
        {
            const double flen = (fx1 - fx0) * 1e6;
            const double fwid = (fy1 - fy0) * 1e6;
            const double fdep = std::max(0.0, (zSub - fz0) * 1e6);
            Info << "  Frame t=" << runTime.value()*1e6 << " us | x=[" << fx0*1e6 << "," << fx1*1e6 << "] L=" << flen
                 << " um, W_max=" << fwid << " um, D_max=" << fdep << " um, Vol=" << instVol*1e18 << " um^3" << nl;
            if (tI >= 2) frameLens.push_back(flen);
        }
    }

    runTime.setTime(timeDirs.last(), timeDirs.size() - 1);
    volScalarField Tf(IOobject("T", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE), mesh);
    volScalarField aMf(IOobject("alpha.metal", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE), mesh);

    scalar tSideMax = 0.0, tBotMax = 0.0, tX0=0, tX1=0, tY0=0, tY1=0, tSideMetal=0;
    forAll(Tf.boundaryField(), pI)
    {
        const word& pName = mesh.boundaryMesh()[pI].name();
        if (pName == "sides")
        {
            const scalarField& tb = Tf.boundaryField()[pI];
            const vectorField& fb = mesh.boundary()[pI].Cf();
            const scalarField& amB = aMf.boundaryField()[pI];
            forAll(tb, fi)
            {
                tSideMax = std::max(tSideMax, tb[fi]);
                if (amB[fi] >= 0.5) tSideMetal = std::max(tSideMetal, tb[fi]);
                if (fb[fi].x() < -99e-6) tX0 = std::max(tX0, tb[fi]);
                if (fb[fi].x() > 539e-6) tX1 = std::max(tX1, tb[fi]);
                if (fb[fi].y() < 1e-6) tY0 = std::max(tY0, tb[fi]);
                if (fb[fi].y() > 539e-6) tY1 = std::max(tY1, tb[fi]);
            }
        }
        if (pName == "bottom") tBotMax = max(Tf.boundaryField()[pI]);
    }
    Info << "  Side wall max T [K]: X0=" << tX0 << " X1=" << tX1 << " Y0=" << tY0 << " Y1=" << tY1 << " (metal=" << tSideMetal << ")" << nl;

    const int nBins = 10;
    const double dxBin = (xMax - xMin) / nBins;
    std::vector<double> y0L(nBins, GREAT), y1L(nBins, -GREAT), z0L(nBins, GREAT), z1Bead(nBins, -GREAT);
    std::vector<double> y0S(nBins, GREAT), y1S(nBins, -GREAT), z0S(nBins, GREAT);
    std::vector<bool> hasL(nBins, false), hasS(nBins, false);

    double totMeltedVol = 0.0;
    forAll(C, i)
    {
        if (everMeltL[i]) totMeltedVol += V[i];
        const double x = C[i].x(), y = C[i].y(), z = C[i].z();
        if (x < xMin || x >= xMax) continue;
        const int b = std::min(nBins - 1, std::max(0, int((x - xMin) / dxBin)));

        if (everMeltL[i])
        {
            hasL[b] = true;
            y0L[b] = std::min(y0L[b], y);
            y1L[b] = std::max(y1L[b], y);
            z0L[b] = std::min(z0L[b], z);
        }
        if (everMeltS[i])
        {
            hasS[b] = true;
            y0S[b] = std::min(y0S[b], y);
            y1S[b] = std::max(y1S[b], y);
            z0S[b] = std::min(z0S[b], z);
        }
        if (aMf[i] >= 0.5 && std::abs(y - yCen) <= 20e-6)
        {
            z1Bead[b] = std::max(z1Bead[b], z);
        }
    }

    auto stats = [](const std::vector<double>& vals) {
        double sum = 0.0, sum2 = 0.0;
        for (double v : vals) { sum += v; sum2 += v*v; }
        double mean = vals.empty() ? 0.0 : sum / vals.size();
        double var = vals.size() > 1 ? std::max(0.0, sum2/vals.size() - mean*mean) : 0.0;
        return std::make_pair(mean, std::sqrt(var));
    };

    std::vector<double> wL, dL, wS, dS, hBead;
    for (int b = 0; b < nBins; ++b)
    {
        if (hasL[b])
        {
            wL.push_back((y1L[b] - y0L[b]) * 1e6);
            dL.push_back(std::max(0.0, (zSub - z0L[b]) * 1e6));
            if (z1Bead[b] > zSub) hBead.push_back((z1Bead[b] - zSub) * 1e6);
        }
        if (hasS[b])
        {
            wS.push_back((y1S[b] - y0S[b]) * 1e6);
            dS.push_back(std::max(0.0, (zSub - z0S[b]) * 1e6));
        }
    }

    auto sWL = stats(wL), sDL = stats(dL), sWS = stats(wS), sDS = stats(dS), sH = stats(hBead), sL = stats(frameLens);

    Info << "\n================ VAGLIO LBF STEADY-STATE SUMMARY ================" << nl
         << "Frames analyzed  : " << (timeDirs.size() - 1) << nl
         << "Steady X window  : [" << xMin*1e6 << ", " << xMax*1e6 << "] um (" << wL.size() << "/10 bins melted)" << nl
         << "W (T>=Tm) [um]   : " << sWL.first << " +- " << sWL.second << nl
         << "D (T>=Tm) [um]   : " << sDL.first << " +- " << sDL.second << " (below zSub=" << zSub*1e6 << " um)" << nl
         << "L (T>=Tm) [um]   : " << sL.first  << " +- " << sL.second  << " (t >= frame 2)" << nl
         << "W (T>=Ts) [um]   : " << sWS.first << " +- " << sWS.second << nl
         << "D (T>=Ts) [um]   : " << sDS.first << " +- " << sDS.second << nl
         << "H_bead    [um]   : " << sH.first  << " +- " << sH.second  << " (above zSub)" << nl
         << "Peak / Cumul Vol : " << peakInstVol << " / " << (totMeltedVol * 1e18) << " um^3" << nl
         << "Peak T / Tside / Tbot : " << globalTmax << " / " << tSideMax << " / " << tBotMax << " K" << nl
         << "=================================================================" << endl;

    return 0;
}
