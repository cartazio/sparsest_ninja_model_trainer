{-# LANGUAGE BangPatterns #-}
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE FlexibleContexts #-}
{-# LANGUAGE FunctionalDependencies #-}
{-# LANGUAGE GADTs #-}
{-# LANGUAGE KindSignatures #-}
{-# LANGUAGE MultiParamTypeClasses #-}
{-# LANGUAGE TypeFamilies #-}
{-# LANGUAGE TypeOperators #-}

module SpMMTypecheck where

import Control.Monad (unless, when)
import Data.Array.IO (IOArray, newArray, readArray, writeArray)
import Data.Int (Int64)
import Data.Kind (Type)

data Nat = Z | S Nat

data Shape (rank :: Nat) a where
  Nil :: Shape 'Z a
  (:*) :: !a -> !(Shape rank a) -> Shape ('S rank) a

infixr 5 :*

type Index rank = Shape rank Int
type R2 = 'S ('S 'Z)

data AddressRange a =
  AddressRange { leastAddress :: !a, greatestAddress :: !a }

class Layout form rank | form -> rank where
  type Address form :: Type
  type LogicalForm form :: Type
  logicalShape :: form -> Index rank
  blockExtent :: form -> Index rank
  logicalForm :: form -> LogicalForm form
  compareIndex :: form -> Index rank -> Index rank -> Ordering
  toAddress :: form -> Index rank -> Maybe (Address form)
  toIndex :: form -> Address form -> Index rank
  addressRange :: form -> Maybe (AddressRange (Address form))
  nextAddress :: form -> Address form -> Maybe (Address form)
  previousAddress :: form -> Address form -> Maybe (Address form)
  seekGE
    :: form -> Index rank -> Maybe (Address form)
    -> Maybe (Index rank, Address form)
  seekLE
    :: form -> Index rank -> Maybe (Address form)
    -> Maybe (Index rank, Address form)
  addressPopulation :: form -> AddressRange (Address form) -> Int
  shiftAddress :: form -> Address form -> Int64 -> Maybe (Address form)

data Array2 form = Array2
  { array2Layout :: form
  , readArray2Address :: Address form -> IO Double
  , writeArray2Address :: Address form -> Double -> IO ()
  }

shape2 :: Index R2 -> (Int, Int)
shape2 (rows :* columns :* Nil) = (rows, columns)

forManifestAddresses
  :: Layout form rank
  => form
  -> (Address form -> IO ())
  -> IO ()
forManifestAddresses form use =
  case addressRange form of
    Nothing -> pure ()
    Just range -> do
      let population = addressPopulation form range
      when (population <= 0) $
        ioError (userError "Layout law violation: non-positive address population")
      go population (leastAddress range)
  where
    go 1 address = use address
    go remaining address = do
      use address
      case nextAddress form address of
        Nothing ->
          ioError (userError "Layout law violation: address chain ended early")
        Just next -> go (remaining - 1) next

spmm
  :: (Layout left R2, Layout right R2, Layout output R2)
  => Array2 left
  -> Array2 right
  -> Array2 output
  -> IO ()
spmm left right output = do
  let leftForm = array2Layout left
      rightForm = array2Layout right
      outputForm = array2Layout output
      (rowCount, contracted) = shape2 (logicalShape leftForm)
      rightShape@(rightRows, columnCount) =
        shape2 (logicalShape rightForm)
      outputShape = shape2 (logicalShape outputForm)

  unless (rightRows == contracted && outputShape == (rowCount, columnCount)) $
    ioError
      (userError
        ("spmm: incompatible logical shapes: left "
          ++ show (rowCount, contracted)
          ++ ", right " ++ show rightShape
          ++ ", output " ++ show outputShape))

  rows <- newArray (0, rowCount - 1) [] ::
    IO (IOArray Int [(Int, Double)])

  forManifestAddresses leftForm $ \leftAddress -> do
    let i :* j :* Nil = toIndex leftForm leftAddress
    unless (0 <= i && i < rowCount && 0 <= j && j < contracted) $
      ioError (userError "spmm: sparse layout produced an out-of-shape index")
    value <- readArray2Address left leftAddress
    oldRow <- readArray rows i
    writeArray rows i ((j, value) : oldRow)

  forManifestAddresses outputForm $ \outputAddress -> do
    let i :* k :* Nil = toIndex outputForm outputAddress
    unless (0 <= i && i < rowCount && 0 <= k && k < columnCount) $
      ioError (userError "spmm: dense output layout produced an out-of-shape index")
    sparseRow <- readArray rows i
    value <- dot rightForm sparseRow k 0.0
    writeArray2Address output outputAddress value
  where
    dot rightForm row k = go row
      where
        go [] !accumulator = pure accumulator
        go ((j, leftValue) : rest) !accumulator =
          case toAddress rightForm (j :* k :* Nil) of
            Nothing ->
              ioError
                (userError "spmm: right layout is not logically dense")
            Just rightAddress -> do
              rightValue <- readArray2Address right rightAddress
              go rest (accumulator + leftValue * rightValue)
