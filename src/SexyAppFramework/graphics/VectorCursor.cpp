/*
 * Copyright (C) 2026 Zhou Qiankang <wszqkzqk@qq.com>
 *
 * SPDX-License-Identifier: LGPL-3.0-or-later
 *
 * This file is part of PvZ-Portable.
 *
 * PvZ-Portable is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * PvZ-Portable is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with PvZ-Portable. If not, see <https://www.gnu.org/licenses/>.
 */

#include "graphics/VectorCursor.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <span>
#include <vector>

#include "SexyAppBase.h"
#include "graphics/Color.h"
#include "graphics/GLRenderer.h"
#include "misc/Debug.h"
#include "misc/SexyVector.h"

namespace Sexy
{

namespace
{

enum CursorShape
{
	SHAPE_POINTER,
	SHAPE_HAND,
	SHAPE_DRAGGING,
	SHAPE_TEXT,
	NUM_CURSOR_SHAPES
};

constexpr float kOutlineWidth = 1.5f;
constexpr float kOuterFeather = 0.8f;
constexpr float kEdgeFeather = 0.35f;
constexpr float kEarEpsilon = 1e-6f;
constexpr float kMiterLimit = 2.5f;

// Single closed contours in screen coordinates (clockwise visually, interior on the left of each edge).
const SexyVector2 kPointerContour[] = {
	{ 0.0f, 0.0f }, { 11.0f, 11.1f }, { 6.5f, 11.1f }, { 9.0f, 17.6f },
	{ 6.5f, 18.5f }, { 4.0f, 12.0f }, { 0.0f, 15.6f },
};

const SexyVector2 kHandContour[] = {
	{ 0.0f, 0.0f }, { 1.6f, 0.9f }, { 1.6f, 8.2f },
	{ 2.3f, 5.4f }, { 3.6f, 5.2f }, { 4.8f, 6.0f }, { 4.8f, 9.6f },
	{ 5.4f, 6.6f }, { 6.6f, 6.6f }, { 7.6f, 7.5f }, { 7.6f, 10.8f },
	{ 8.2f, 8.2f }, { 9.3f, 8.8f }, { 10.0f, 10.2f }, { 9.0f, 15.2f },
	{ 7.4f, 18.0f }, { 0.4f, 18.0f }, { -1.8f, 14.6f },
	{ -4.8f, 10.8f }, { -4.6f, 8.8f }, { -3.0f, 8.6f }, { -1.6f, 10.4f },
	{ -1.6f, 0.9f },
};

const SexyVector2 kDraggingContour[] = {
	{ 0.0f, -8.2f }, { 2.6f, -5.0f }, { 1.1f, -5.0f }, { 1.1f, -1.1f },
	{ 5.0f, -1.1f }, { 5.0f, -2.6f }, { 8.2f, 0.0f }, { 5.0f, 2.6f },
	{ 5.0f, 1.1f }, { 1.1f, 1.1f }, { 1.1f, 5.0f }, { 2.6f, 5.0f },
	{ 0.0f, 8.2f }, { -2.6f, 5.0f }, { -1.1f, 5.0f }, { -1.1f, 1.1f },
	{ -5.0f, 1.1f }, { -5.0f, 2.6f }, { -8.2f, 0.0f }, { -5.0f, -2.6f },
	{ -5.0f, -1.1f }, { -1.1f, -1.1f }, { -1.1f, -5.0f }, { -2.6f, -5.0f },
};

const SexyVector2 kTextContour[] = {
	{ -3.4f, -8.2f }, { 3.4f, -8.2f }, { 3.4f, -6.5f }, { 1.0f, -6.5f },
	{ 1.0f, 6.5f }, { 3.4f, 6.5f }, { 3.4f, 8.2f }, { -3.4f, 8.2f },
	{ -3.4f, 6.5f }, { -1.0f, 6.5f }, { -1.0f, -6.5f }, { -3.4f, -6.5f },
};

float Cross(const SexyVector2& theA, const SexyVector2& theB)
{
	return theA.x * theB.y - theA.y * theB.x;
}

SexyVector2 Miter(const SexyVector2& thePrev, const SexyVector2& theNext)
{
	const SexyVector2 aDir = (thePrev + theNext).Normalize();
	return aDir / std::max(aDir.Dot(theNext), 1.0f / kMiterLimit);
}

SexyVector2 Rotate(const SexyVector2& theV, float theAngle)
{
	const float aCos = std::cos(theAngle), aSin = std::sin(theAngle);
	return SexyVector2(theV.x * aCos - theV.y * aSin, theV.x * aSin + theV.y * aCos);
}

void AppendTri(std::vector<GLVertex>& theOut, const SexyVector2& theA, const SexyVector2& theB, const SexyVector2& theC,
	uint32_t theColorA, uint32_t theColorB, uint32_t theColorC)
{
	theOut.push_back(MakeVertex(theA.x, theA.y, theColorA, 0, 0, kFullUvBounds));
	theOut.push_back(MakeVertex(theB.x, theB.y, theColorB, 0, 0, kFullUvBounds));
	theOut.push_back(MakeVertex(theC.x, theC.y, theColorC, 0, 0, kFullUvBounds));
}

void AppendTri(std::vector<GLVertex>& theOut, const SexyVector2& theA, const SexyVector2& theB, const SexyVector2& theC, uint32_t theColor)
{
	AppendTri(theOut, theA, theB, theC, theColor, theColor, theColor);
}

void AppendQuad(std::vector<GLVertex>& theOut, const SexyVector2& theInner0, const SexyVector2& theInner1,
	const SexyVector2& theOuter1, const SexyVector2& theOuter0, uint32_t theInnerColor, uint32_t theOuterColor)
{
	AppendTri(theOut, theInner0, theInner1, theOuter1, theInnerColor, theInnerColor, theOuterColor);
	AppendTri(theOut, theInner0, theOuter1, theOuter0, theInnerColor, theOuterColor, theOuterColor);
}

template <typename EmitTri>
void Triangulate(std::span<const SexyVector2> thePts, EmitTri theEmit)
{
	std::vector<int> aRemaining(thePts.size());
	for (int i = 0; i < static_cast<int>(thePts.size()); ++i)
		aRemaining[i] = i;

	while (aRemaining.size() > 3)
	{
		const int aCount = static_cast<int>(aRemaining.size());
		bool aClipped = false;
		for (int i = 0; i < aCount; ++i)
		{
			const int aIdxA = aRemaining[(i + aCount - 1) % aCount];
			const int aIdxB = aRemaining[i];
			const int aIdxC = aRemaining[(i + 1) % aCount];
			const SexyVector2& aA = thePts[aIdxA];
			const SexyVector2& aB = thePts[aIdxB];
			const SexyVector2& aC = thePts[aIdxC];
			if (Cross(aB - aA, aC - aA) <= kEarEpsilon)
				continue;

			bool aBlocked = false;
			for (int aIdxP : aRemaining)
			{
				if (aIdxP == aIdxA || aIdxP == aIdxB || aIdxP == aIdxC)
					continue;
				const SexyVector2& aP = thePts[aIdxP];
				if (Cross(aB - aA, aP - aA) >= 0.0f && Cross(aC - aB, aP - aB) >= 0.0f && Cross(aA - aC, aP - aC) >= 0.0f)
				{
					aBlocked = true;
					break;
				}
			}
			if (aBlocked)
				continue;

			theEmit(aIdxA, aIdxB, aIdxC);
			aRemaining.erase(aRemaining.begin() + i);
			aClipped = true;
			break;
		}
		DBG_ASSERTE(aClipped);
		if (!aClipped)
			break;
	}

	if (aRemaining.size() == 3)
		theEmit(aRemaining[0], aRemaining[1], aRemaining[2]);
}

std::vector<GLVertex> BuildCursorMesh(std::span<const SexyVector2> theContour)
{
	const int aCount = static_cast<int>(theContour.size());
	std::vector<SexyVector2> aPts(theContour.begin(), theContour.end());
	float aArea2 = 0.0f;
	for (int i = 0; i < aCount; ++i)
		aArea2 += Cross(aPts[i], aPts[(i + 1) % aCount]);
	if (aArea2 < 0.0f)
		std::reverse(aPts.begin(), aPts.end());

	std::vector<SexyVector2> aNormals(aCount);
	for (int i = 0; i < aCount; ++i)
	{
		const SexyVector2 aEdge = aPts[(i + 1) % aCount] - aPts[i];
		aNormals[i] = SexyVector2(aEdge.y, -aEdge.x).Normalize();
	}

	const uint32_t aBlack = Color::Black.ToGLColor();
	const uint32_t aBlackClear = aBlack & 0x00FFFFFFu;
	const uint32_t aWhite = Color::White.ToGLColor();
	const uint32_t aWhiteClear = aWhite & 0x00FFFFFFu;
	const float aOuterRadius = kOutlineWidth + kOuterFeather;
	constexpr float kMaxArcStep = std::numbers::pi_v<float> / 6.0f;

	std::vector<std::array<int, 3>> aTris;
	Triangulate(aPts, [&](int theA, int theB, int theC) {
		aTris.push_back({ theA, theB, theC });
	});

	std::vector<SexyVector2> aRingPrev(aCount), aRingNext(aCount), aOuterPrev(aCount), aOuterNext(aCount);
	std::vector<float> aSweeps(aCount);
	for (int i = 0; i < aCount; ++i)
	{
		const SexyVector2& aPrev = aNormals[(i + aCount - 1) % aCount];
		const SexyVector2& aNext = aNormals[i];
		aSweeps[i] = std::atan2(Cross(aPrev, aNext), aPrev.Dot(aNext));
		if (aSweeps[i] > 0.0f)
		{
			aRingPrev[i] = aPts[i] + aPrev * kOutlineWidth;
			aRingNext[i] = aPts[i] + aNext * kOutlineWidth;
			aOuterPrev[i] = aPts[i] + aPrev * aOuterRadius;
			aOuterNext[i] = aPts[i] + aNext * aOuterRadius;
		}
		else
		{
			const SexyVector2 aMiter = Miter(aPrev, aNext);
			aRingPrev[i] = aRingNext[i] = aPts[i] + aMiter * kOutlineWidth;
			aOuterPrev[i] = aOuterNext[i] = aPts[i] + aMiter * aOuterRadius;
		}
	}

	std::vector<GLVertex> aMesh;
	for (const auto& aTri : aTris)
		AppendTri(aMesh, aPts[aTri[0]], aPts[aTri[1]], aPts[aTri[2]], aBlack);
	for (int i = 0; i < aCount; ++i)
	{
		const int aNext = (i + 1) % aCount;
		AppendQuad(aMesh, aPts[i], aPts[aNext], aRingPrev[aNext], aRingNext[i], aBlack, aBlack);
		AppendQuad(aMesh, aRingNext[i], aRingPrev[aNext], aOuterPrev[aNext], aOuterNext[i], aBlack, aBlackClear);
	}
	for (int i = 0; i < aCount; ++i)
	{
		if (aSweeps[i] <= 0.0f)
			continue;
		const SexyVector2& aPrev = aNormals[(i + aCount - 1) % aCount];
		const int aSegs = std::max(1, static_cast<int>(std::ceil(aSweeps[i] / kMaxArcStep)));
		SexyVector2 aDir0 = aPrev;
		for (int s = 1; s <= aSegs; ++s)
		{
			const SexyVector2 aDir1 = Rotate(aPrev, aSweeps[i] * s / aSegs);
			const SexyVector2 aR0 = aPts[i] + aDir0 * kOutlineWidth;
			const SexyVector2 aR1 = aPts[i] + aDir1 * kOutlineWidth;
			const SexyVector2 aO0 = aPts[i] + aDir0 * aOuterRadius;
			const SexyVector2 aO1 = aPts[i] + aDir1 * aOuterRadius;
			AppendTri(aMesh, aPts[i], aR0, aR1, aBlack);
			AppendQuad(aMesh, aR0, aR1, aO1, aO0, aBlack, aBlackClear);
			aDir0 = aDir1;
		}
	}

	std::vector<SexyVector2> aInset(aCount), aEdgeOut(aCount);
	for (int i = 0; i < aCount; ++i)
	{
		const SexyVector2& aNext = aNormals[i];
		const SexyVector2 aMiter = Miter(aNormals[(i + aCount - 1) % aCount], aNext);
		aInset[i] = aPts[i] - aMiter * kEdgeFeather;
		aEdgeOut[i] = aPts[i] + aMiter * kEdgeFeather;
	}
	for (const auto& aTri : aTris)
		AppendTri(aMesh, aInset[aTri[0]], aInset[aTri[1]], aInset[aTri[2]], aWhite);
	for (int i = 0; i < aCount; ++i)
	{
		const int aNext = (i + 1) % aCount;
		AppendQuad(aMesh, aInset[i], aInset[aNext], aEdgeOut[aNext], aEdgeOut[i], aWhite, aWhiteClear);
	}
	return aMesh;
}

CursorShape ShapeForCursor(int theCursorNum)
{
	switch (theCursorNum)
	{
		case CURSOR_HAND:     return SHAPE_HAND;
		case CURSOR_DRAGGING: return SHAPE_DRAGGING;
		case CURSOR_TEXT:     return SHAPE_TEXT;
		default:              return SHAPE_POINTER;
	}
}

}

void DrawVectorCursor(GLRenderer& theRenderer, int theCursorNum, float theX, float theY)
{
	static const std::array<std::vector<GLVertex>, NUM_CURSOR_SHAPES> sMeshes = {
		BuildCursorMesh(kPointerContour),
		BuildCursorMesh(kHandContour),
		BuildCursorMesh(kDraggingContour),
		BuildCursorMesh(kTextContour),
	};

	theRenderer.EmitOverlayTris(sMeshes[ShapeForCursor(theCursorNum)], theX, theY);
}

}
